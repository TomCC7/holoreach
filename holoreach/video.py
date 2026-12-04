"""Native MuJoCo RGB + translucent full target ghost + metric wrist links."""
import json
import subprocess
import numpy as np
from .planar import world_pose
import mujoco
from PIL import Image, ImageDraw
from .config import DT, disk_guard


class Video:
    def __init__(self,path,model,width=640,height=360):
        disk_guard(path,reserve=256*1024**2)
        self.path=path
        self.model=model
        model.vis.global_.offwidth=max(width,model.vis.global_.offwidth)
        model.vis.global_.offheight=max(height,model.vis.global_.offheight)
        self.renderer=mujoco.Renderer(model,height=height,width=width)
        self.reference=mujoco.MjData(model)
        self.width,self.height=width,height
        self.cam=mujoco.MjvCamera()
        self.cam.azimuth=135
        self.cam.elevation=-18
        self.cam.distance=3.
        self.count=0
        self.process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24',
                                       '-video_size',f'{width}x{height}','-framerate','50','-i','-',
                                       '-an','-c:v','libvpx-vp9','-pix_fmt','yuv420p','-b:v','0','-crf','34',
                                       '-deadline','realtime','-cpu-used','6',str(path)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)

    def frame(self,data,clip,tick,metrics):
        m=self.model
        self.cam.lookat[:]=world_pose(data.qpos)[0]+np.array([0,0,.8])
        # Actual rendered physical state with world-space error connectors.
        self.renderer.update_scene(data,camera=self.cam)
        scene=self.renderer.scene
        for j,site in enumerate(['left_wrist','right_wrist']):
            target=clip.arrays['p'][tick,j+1]
            actual=data.site_xpos[m.site(site).id]
            geom=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).flatten(),np.array([1.,.3,.1,1.],dtype=np.float32))
            mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.006,actual,target)
            scene.ngeom+=1
        actual=self.renderer.render().copy()
        # A separate immutable reference state, not actuation through q_ref.
        ref=self.reference
        ref.qpos[:]=clip.arrays['native_qpos'][tick]
        from .config import controller_spec
        ref.qvel[:]=0
        mujoco.mj_forward(m,ref)
        self.renderer.update_scene(ref,camera=self.cam)
        for i in range(self.renderer.scene.ngeom):
            geom=self.renderer.scene.geoms[i]
            if geom.objtype==mujoco.mjtObj.mjOBJ_GEOM and m.geom_bodyid[geom.objid]>0:
                geom.rgba[:]=(.1,.75,1.,1.)
                geom.emission=.2
        ghost=self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        seg=self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        ids=seg[...,0]
        safe=np.clip(ids,0,m.ngeom-1)
        mask=(ids>=0)&(seg[...,1]==mujoco.mjtObj.mjOBJ_GEOM)&(m.geom_bodyid[safe]>0)
        alpha=mask[...,None]*.3
        image=Image.fromarray((actual*(1-alpha)+ghost*alpha).astype(np.uint8))
        draw=ImageDraw.Draw(image)
        draw.rectangle((0,0,self.width,46),fill=(10,15,20))
        draw.text((8,6),f"R1Pro 50 Hz | 1x | t={self.count*DT:.2f}s | target ghost cyan",fill='white')
        draw.text((8,25),f"wrist {metrics['pos_mm']:.1f} mm | {metrics['ori_deg']:.2f} deg | measured post-step",fill='white')
        self.process.stdin.write(np.asarray(image).tobytes())
        self.count+=1

    def close(self):
        self.process.stdin.close()
        error=self.process.stderr.read().decode()
        code=self.process.wait(timeout=120)
        self.renderer.close()
        if code:
            raise RuntimeError(error)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(self.path)]))['streams'][0]
        assert probe['codec_name']=='vp9' and probe['pix_fmt']=='yuv420p'
        assert int(probe['nb_read_frames'])==self.count
        assert probe['r_frame_rate']=='50/1'
        disk_guard(self.path)
        return dict(codec=probe['codec_name'],pixel_format=probe['pix_fmt'],frames=self.count,fps=50,speed=1.,duration=self.count*DT,
                    hud='post-step wrist position/orientation from same state as video')
