"""Render synchronized OpenSprite A/B trials and solver-rate contact traces on macOS."""

import argparse
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xsoma.opensprite import terrain
from xsoma.opensprite.assets import DT, robot, scene
from xsoma.opensprite.contact_eval import step_with_contacts
from xsoma.opensprite.contacts import touchdowns
from xsoma.opensprite.directions import smooth
from xsoma.scene import _hfield
from opensprite_control import Controller

RESULTS = ROOT / 'results/opensprite'
POLICIES = ('arm-swing', 'soft-contact')
SEQ = json.loads((RESULTS / 'mix/directions.json').read_text())
PHASES = SEQ['phases']
FIELD = terrain.generate(SEQ['terrain_seed'])
FPS = round(1/DT)
SUB = robot.DECIMATION
HZ = SUB * FPS
BOUNDS = np.rint(np.cumsum([0] + [p['duration_s'] for p in PHASES])*FPS).astype(int)
FRAMES = int(BOUNDS[-1])
CACHE = ROOT / 'runs/contact-video'
OUT = RESULTS / 'soft-contact'
W, H = 1920, 1080


def commands():
    ramp = round(SEQ['ramp_seconds']/DT)
    previous = np.zeros(3)
    for k, phase in enumerate(PHASES):
        target = np.array(phase['target'], float)
        length = BOUNDS[k+1] - BOUNDS[k]
        for i in range(length):
            cmd = previous + (target-previous)*smooth((i+1)/ramp)
            if phase['brake_at_end']:
                cmd *= smooth((length-i-1)/(ramp-1))
            yield cmd
        previous = cmd


def simulate(name):
    package = RESULTS / name / 'actor'
    ctrl = Controller(package)
    m = ctrl.model = terrain.replay_model(FIELD)
    assert np.isclose(m.opt.timestep, 1/HZ)
    ctrl.root = m.body('robot/pelvis_link').id
    d = ctrl.data = mj.MjData(m)
    ctrl.reset()
    d.qpos[:2] = SEQ['initial_xy']
    d.qpos[3:7] = SEQ['initial_quaternion_wxyz']
    mj.mj_forward(m, d)
    ctrl.history[:] = ctrl.observation()
    feet = [m.geom(f'robot/{side}_foot_collision').id for side in ('left', 'right')]
    ground = m.geom('terrain').id
    jac, wrench = np.empty((3, m.nv)), np.empty(6)
    q = np.empty((FRAMES, m.nq))
    motion = np.empty((FRAMES, 3))
    trace = np.zeros((FRAMES, SUB, 2, 3))
    cmd = np.array(list(commands()))
    for i, target in enumerate(cmd):
        step_with_contacts(ctrl, target, trace[i], feet, ground, jac, wrench)
        r = d.xmat[ctrl.root].reshape(3, 3)
        if d.qpos[2] < .25 or r[2, 2] < .3 or not np.isfinite(d.qvel).all():
            raise RuntimeError(f'{name} fell at {d.time:.3f} s')
        yaw = np.arctan2(r[1, 0], r[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = d.qvel[:2]
        motion[i] = [c*x+s*y, -s*x+c*y, r[2] @ d.qvel[3:6]]
        q[i] = d.qpos
    force, closing, slip = trace.reshape(-1, 2, 3).T
    foot, t = touchdowns(force)
    order = np.argsort(t)
    t, foot = t[order], foot[order]
    speed = closing[foot, t]
    peaks = np.array([force[f, j:j+30].max() for f, j in zip(foot, t)])
    assert t[-1]+30 <= force.shape[1]
    pitch_ids = [robot.JOINT_NAMES.index(f'{side}_shoulder_pitch_joint')+7 for side in ('left', 'right')]
    pitch = np.degrees(q[:, pitch_ids])*[-1, 1]
    sha = json.loads((package / 'contract.json').read_text())['policy_onnx_sha256']
    np.savez(CACHE / f'{name}.npz', q=q, cmd=cmd, motion=motion, force=force, t=t, foot=foot,
             speed=speed, peaks=peaks, pitch=pitch, sha=sha)
    phases = []
    for p, start, end in zip(PHASES, BOUNDS, BOUNDS[1:]):
        start += min(FPS, (end-start)//2)
        end -= round(SEQ['ramp_seconds']*FPS) if p['brake_at_end'] else 0
        phases.append(dict(action=p['action'], mean_velocity=motion[start:end].mean(0).round(4).tolist()))
    print(name, 'bounds', q[:, :2].min(0), q[:, :2].max(0), 'angle', abs(pitch).max(),
          'speed', speed.max(), 'force', force.max(), 'events', len(t))
    print('Mean touchdown, peak, slip', speed.mean(), peaks.mean(), slip.sum()/force.sum())
    print(np.array([p['mean_velocity'] for p in phases]).round(3))
    return dict(policy_sha256=sha, count=len(t), mean_speed_m_s=speed.mean(), mean_peak_N=peaks.mean(),
                p95_peak_N=np.percentile(peaks, 95), max_load_N=force.max(), slip_m_s=slip.sum()/force.sum(),
                phases=phases, landings=[dict(time_s=(j+1)/HZ, foot=('L', 'R')[f], speed_m_s=v, peak_N=p)
                                        for j, f, v, p in zip(t, foot, speed, peaks)])


def record():
    CACHE.mkdir(exist_ok=True, parents=True)
    report = dict(terrain_seed=SEQ['terrain_seed'], seconds=FRAMES/FPS, physics_hz=HZ, policy_hz=FPS,
                  peak_window_ms=60, trials={name: simulate(name) for name in POLICIES})
    (OUT / 'comparison.json').write_text(json.dumps(report, indent=2)+'\n')


def studio():
    spec = scene.scene_spec(visual=True)
    spec.delete(spec.geom('terrain'))
    floor = _hfield(spec, 'terrain', FIELD.heights_m[:141, :271], FIELD.x0, FIELD.x0, FIELD.cfg.horizontal_scale)
    spec.add_texture(name='sky', type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.06, .1, .14], rgb2=[.3, .4, .49], width=512, height=3072)
    spec.add_texture(name='grid', type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.27, .34, .41], rgb2=[.32, .40, .46], width=512, height=512)
    mat = spec.add_material(name='grid', texrepeat=[2, 2], texuniform=True, reflectance=0, specular=.1)
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    floor.material = 'grid'
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 600
    spec.visual.quality.shadowsize = 2048
    spec.visual.quality.offsamples = 4
    spec.visual.rgba.haze = [.15, .2, .25, 1]
    m = spec.compile()
    scene.apply_options(m)
    m.stat.extent = 2.
    m.stat.center[:] = [4, 9, .45]
    m.vis.map.znear, m.vis.map.zfar = .005, 30
    m.vis.map.fogstart, m.vis.map.fogend = .95, 2.9
    m.vis.headlight.ambient[:] = [.29, .32, .36]
    m.vis.headlight.diffuse[:] = [.32, .32, .32]
    m.vis.headlight.specular[:] = [.1, .1, .1]
    m.light_dir[0] = [.55, .55, -.8]
    m.light_diffuse[0] = [.74, .7, .64]
    m.light_specular[0] = [.1, .1, .1]
    m.light_castshadow[0] = 1
    m.vis.map.shadowclip, m.vis.map.shadowscale = 2., 1.15
    m.geom_rgba[(m.geom_contype != 0) & (m.geom_bodyid != 0), 3] = 0
    return m


PANEL, BASE, GRID = '#112030', '#0a1521', '#314558'
INK, MUTED, DIM = '#f4f8fe', '#b9cbdb', '#91aabd'
SIDES = ('#54e5d0', '#ffbd61')
WINDOW = 3
HALF = W//2


@lru_cache(None)
def font(size, weight):
    file = {'b': 'Arial Bold', 'n': 'Arial', 'd': 'DIN Alternate Bold'}[weight]
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/'+file+'.ttf', size)


def label(draw, x, y, text, size, color=INK, weight='b', align='l'):
    draw.text((x, y), text, font=font(size, weight), fill=color, anchor=align+'m')


def dot(draw, x, y, r, color):
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)


def trace_lines(canvas, left, top, w, h, values, span, low, high):
    # Draw every physics sample, including narrow spikes between video frames.
    scale = 3
    layer = Image.new('RGBA', (scale*(w+12), scale*(h+12)))
    draw = ImageDraw.Draw(layer)
    x = (6+w+np.arange(1-values.shape[1], 1)*w/span)*scale
    for channel, tint in zip(values, SIDES):
        y = (6+(high-channel)*h/(high-low))*scale
        pts = np.column_stack((x, y)).astype(np.int32)
        if len(pts) > 1:
            draw.line(pts.ravel().tolist(), fill=tint, width=7, joint='curve')
        dot(draw, x[-1], y[-1], 12, tint)
    layer = layer.resize((w+12, h+12), Image.Resampling.LANCZOS)
    canvas.paste(layer, (left-6, top-6), layer)


def shoulder(frame, x, i, run):
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((x+486, 110, x+928, 633), radius=18, fill=PANEL)
    label(draw, x+506, 137, 'Footwork', 21)
    label(draw, x+908, 137, 'Mixed terrain', 18, MUTED, 'n', 'r')
    label(draw, x+506, 446, 'Shoulder swing', 21)
    label(draw, x+908, 446, '2 s', 17, MUTED, 'n', 'r')
    for tick, y in zip(('+15°', '0°', '−15°'), (482, 529, 576)):
        label(draw, x+545, y, tick, 16, MUTED, 'n', 'r')
        draw.line((x+560, y, x+903, y), GRID if y != 529 else '#567185')
    pitch = run['pitch'][max(i-2*FPS, 0):i+1]
    trace_lines(frame, x+560, 482, 343, 94, pitch.T, 2*FPS, -15, 15)
    for side, word in enumerate(('Left', 'Right')):
        u = x+518+side*209
        dot(draw, u, 606, 5, SIDES[side])
        label(draw, u+14, 606, word, 19, SIDES[side])
        label(draw, u+151, 606, f'{pitch[-1, side]:+.1f}°', 21, SIDES[side], 'b', 'r')


def telemetry(frame, x, i, run):
    draw = ImageDraw.Draw(frame)
    end = (i+1)*SUB
    span = HZ*WINDOW
    start = max(0, end-span-1)
    events = run['t']
    first, count = np.searchsorted(events, [start, end])
    f = run['force']
    left, width = x+265, 658
    for row, (title, sub, unit, top, labels) in enumerate([
            ('Touchdown speed', 'Last landing', 'm/s', 693, ('0.8', '0.4', '0')),
            ('Contact force', 'Landing peak · 60 ms', 'N', 850, ('800', '400', '0'))]):
        label(draw, x+32, top+8, title, 21)
        if row and count and end-events[count-1] < 30:
            sub = 'Peak so far'
        label(draw, x+32, top+101, sub, 17, MUTED, 'n')
        if count:
            j, side = events[count-1], run['foot'][count-1]
            value = f[side, j:min(j+30, end)].max() if row else run['speed'][count-1]
            text = f'{value:.0f}' if row else f'{value:.2f}'
            color = SIDES[side]
        else:
            text, color = '—', MUTED
        label(draw, x+32, top+53, text, 49, color, 'd')
        label(draw, x+145, top+60, unit, 22, MUTED, 'n')
        for k, tick in enumerate(labels):
            y = top+54*k
            label(draw, left-14, y, tick, 16, DIM, 'n', 'r')
            draw.line((left, y, left+width, y), GRID)
        for k in range(4):
            u = left+round(width*k/3)
            draw.line((u, top, u, top+108), GRID if k < 3 else '#839bac', 1)
            if row:
                label(draw, u, top+27+108, ('−3 s', '−2 s', '−1 s', 'Now')[k], 16, MUTED, 'n', 'm')
        if row:
            trace_lines(frame, left, top, width, 108, f[:, start:end], span, 0, 800)
        else:
            # The connector is a visual guide between measured landings only.
            prev = None
            for n in range(first, count):
                u = left+width*(1-(end-1-events[n])/span)
                y = top+108*(1-run['speed'][n]/.8)
                tint = SIDES[run['foot'][n]]
                if prev is not None and events[n]-events[n-1] < HZ*.65:
                    draw.line((*prev, u, y), '#97aec1', width=2)
                prev = (u, y)
                draw.line((u, top+108, u, y), tint, width=3)
                dot(draw, u, y, 6, tint)
    draw.line((x+32, 825, x+924, 825), GRID)
    draw.rectangle((x, 1011, x+HALF-1, H-1), fill=PANEL)
    finished = np.searchsorted(events+30, end, side='right')
    label(draw, x+32, 1044, 'Run mean', 20, MUTED)
    label(draw, x+179, 1044, f'{finished} landings', 19, MUTED, 'n')
    for key, unit, column, fmt in [('speed', 'm/s', 395, '.3f'), ('peaks', 'N peak', 665, '.0f')]:
        value = format(run[key][:finished].mean(), fmt) if finished else '—'
        label(draw, x+column, 1043, value, 32, INK, 'd')
        label(draw, x+column+98, 1045, unit, 20, MUTED, 'n')


def header(draw, i, cmd):
    phase = np.searchsorted(BOUNDS, i, side='right')-1
    t = (i+1)/FPS
    label(draw, 32, 36, 'OpenSprite', 31)
    label(draw, 223, 37, 'XSoma', 24, MUTED)
    draw.line((340, 18, 340, 55), GRID, 2)
    label(draw, 375, 37, PHASES[phase]['action'], 26)
    label(draw, 686, 37, 'TARGET', 16, DIM, 'b', 'r')
    for k, (key, unit) in enumerate([('Forward', 'm/s'), ('Lateral', 'm/s'), ('Yaw', 'rad/s')]):
        u = 730+k*243
        label(draw, u, 37, key, 19, MUTED, 'n')
        text = f'{cmd[k]:+.2f}' if abs(cmd[k]) > .005 else '0.00'
        label(draw, u+160, 36, text, 24, INK, 'b', 'r')
        label(draw, u+169, 37, unit, 18, MUTED, 'n')
    draw.line((1477, 18, 1477, 55), GRID, 2)
    label(draw, 1514, 37, 'MuJoCo   ·   1×', 20, MUTED)
    label(draw, W-32, 37, f'{t:05.2f} / 37 s', 24, INK, 'b', 'r')
    draw.rectangle((0, 74, W, 78), '#506476')
    draw.rectangle((0, 74, int(W*(i+1)/FRAMES), 78), SIDES[0])
    for mark in BOUNDS[1:-1]:
        u = int(W*mark/FRAMES)
        draw.rectangle((u-2, 74, u+1, 78), BASE)


class Studio:
    def __init__(self):
        self.m = studio()
        self.d = mj.MjData(self.m)
        self.cam = mj.MjvCamera()
        self.renderer = mj.Renderer(self.m, 586, HALF)
        self.size = mj.MjrRect(0, 0, 442, 254)
        self.buf = np.empty((254, 442, 3), np.uint8)

    def view(self, frame, x, i, run):
        m, d, cam, renderer = self.m, self.d, self.cam, self.renderer
        t = (i+1)/FPS
        d.qpos[:] = run['q'][i]
        mj.mj_forward(m, d)
        u, v = run['q'][max(0, i-10):i+11, :2].mean(0)
        d.light_xpos[0] = [u-1.1, v-1.1, 2.]
        front = smooth(max(0., (t-8)/3))-smooth(max(0., (t-16)/2.6))
        cam.distance = 1.62
        cam.azimuth = 10+66*front+15*(1-smooth(t/3))
        cam.elevation = -19-4*front
        az = np.deg2rad(cam.azimuth)
        cam.lookat[:] = [u+.52*np.sin(az), v-.52*np.cos(az), .500]
        renderer.update_scene(d, cam)
        frame.paste(Image.fromarray(renderer.render()), (x, 79))
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((x+32, 106, x+75, 149), radius=10, fill=BASE)
        label(draw, x+54, 127, 'A' if not x else 'B', 24, INK, 'b', 'm')
        label(draw, x+90, 127, 'Arm swing' if not x else 'Soft contact', 30)
        label(draw, x+448, 127, 'BASELINE' if not x else 'RETRAINED', 16, MUTED, 'b', 'r')
        shoulder(frame, x, i, run)
        cam.distance = .56
        cam.azimuth = 16+48*front
        cam.elevation = -14
        cam.lookat[:] = [u, v, .103]
        renderer.update_scene(d, cam)
        ctx = renderer._mjr_context
        mj.mjr_render(self.size, renderer.scene, ctx)
        mj.mjr_readPixels(self.buf, None, self.size, ctx)
        frame.paste(Image.fromarray(self.buf[::-1]), (x+486, 163))
        telemetry(frame, x, i, run)

    def frame(self, i, runs):
        image = Image.new('RGB', (W, H), BASE)
        draw = ImageDraw.Draw(image)
        header(draw, i, runs[0]['cmd'][i])
        for index, run in enumerate(runs):
            self.view(image, index*HALF, i, run)
        draw.rectangle((HALF-2, 79, HALF+1, H), fill='#405267')
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cached', action='store_true')
    mode.add_argument('--record', action='store_true', help='Simulate both controllers without rendering')
    args = parser.parse_args()
    if not args.cached:
        record()
    if args.record:
        return
    runs = []
    for name in POLICIES:
        with np.load(CACHE / f'{name}.npz') as z:
            run = dict(z)
        assert run['sha'] == json.loads((RESULTS / name / 'actor/contract.json').read_text())['policy_onnx_sha256']
        np.testing.assert_array_equal(run['cmd'], np.array(list(commands())))
        assert abs(run['pitch']).max() < 15 and run['force'].max() < 800 and run['speed'].max() < .8
        runs.append(run)
    rig = Studio()
    try:
        if args.preview:
            for i in (0, 193, 612, 1010, 1480, FRAMES-1):
                rig.frame(i, runs).save(CACHE / f'test{i}.png')
            return
        target = OUT / 'comparison.mp4'
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'fast',
               '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(FRAMES):
                if i % 100 == 0:
                    print(f'Frame {i} / {FRAMES}', flush=True)
                frame = rig.frame(i, runs)
                if i == 208:
                    frame.save(CACHE / 'cover.png')
                proc.stdin.write(frame.tobytes())
        if proc.returncode:
            raise RuntimeError('ffmpeg encoding failed')
    finally:
        rig.renderer.close()


if __name__ == '__main__':
    main()
