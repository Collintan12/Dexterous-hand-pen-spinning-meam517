"""Record RGB directly from cameras in the live actor's Isaac Sim stage."""

import json
import shutil
import subprocess

import numpy as np
import torch

from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import PinholeCameraCfg

SIZE = 720


def create_cameras():
    """Create before simulation reset so Isaac initializes the camera sensors."""
    return {
        name: Camera(CameraCfg(
            prim_path=f"/World/Recording/{name}",
            width=SIZE, height=SIZE, update_period=0, data_types=["rgb"],
            spawn=PinholeCameraCfg(
                focal_length=24, horizontal_aperture=24,
                clipping_range=(0.01, 10.0),
            ),
        ))
        for name in ("close", "top")
    }


class IsaacVideoRecorder:
    def __init__(self, env, output, seed, control_dt, center):
        self.env = env
        self.output = output / "videos"
        self.output.mkdir(exist_ok=True)
        self.dt = control_dt
        self.frames = 0
        self.writers = {}
        self.logs = []
        self.views = {}
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("Isaac camera recording requires ffmpeg on PATH")
        center = np.asarray(center, dtype=float)
        target = center + (-0.05, 0, -0.035)
        for name, offset in {"close": (-0.22, -0.23, 0.25), "top": (-0.001, 0, 0.40)}.items():
            eye = target + offset
            camera = env.recording_cameras[name]
            camera.set_world_poses_from_view(
                torch.tensor([eye.tolist()], device=env.device, dtype=torch.float32),
                torch.tensor([target.tolist()], device=env.device, dtype=torch.float32),
            )
            path = self.output / f"trial000_seed{seed}_isaac_{name}.mp4"
            self.views[name] = dict(file=path.name, prim_path=camera.cfg.prim_path,
                                    eye=eye.tolist(), target=target.tolist())
            log = (self.output / f"encode_{name}.log").open("w")
            self.logs.append(log)
            self.writers[name] = subprocess.Popen(
                [ffmpeg, "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(round(1 / self.dt)),
                 "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
                 "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stderr=log,
            )
        # Warm up RTX without advancing physics or rewriting any object state.
        for _ in range(12):
            env.sim.render()

    def capture(self):
        self.env.sim.render()
        for name, camera in self.env.recording_cameras.items():
            camera.update(self.dt, force_recompute=True)
            rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
            if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f"Unexpected Isaac RGB buffer: {rgb.shape}, {rgb.dtype}")
            self.writers[name].stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.frames += 1

    def close(self):
        for writer in self.writers.values():
            writer.stdin.close()
        failures = []
        for name, writer in self.writers.items():
            try:
                code = writer.wait(timeout=30)
            except subprocess.TimeoutExpired:
                writer.kill()
                writer.wait()
                code = -1
            if code:
                failures.append(name)
        for log in self.logs:
            log.close()
        if failures:
            raise RuntimeError(f"Video encoding failed: {failures}; see videos/encode_*.log")
        metadata = dict(
            renderer="Isaac Sim RTX", source="live actor cameras",
            replay=False, width=SIZE, height=SIZE, fps=round(1 / self.dt),
            frames=self.frames, simulation_duration_s=(self.frames - 1) * self.dt,
            frame_time="frame_index * control_dt; includes initial settled state",
            planning_wait_in_video=False, views=self.views,
            lighting="Dome light, intensity 1000, color (0.8, 0.8, 0.8), black background",
        )
        (self.output / "recording.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata
