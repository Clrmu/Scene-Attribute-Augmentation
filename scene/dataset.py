import os
from torch.utils.data import Dataset
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov
import torch
from tqdm import tqdm
from utils.camera_utils import loadCam
from utils.graphics_utils import focal2fov
from gaussian_renderer import render
from utils.image_utils import warp_flow
import torchvision

class FourDGSdataset(Dataset):
    def __init__(
        self,
        dataset,
        args,
        dataset_type
    ):
        self.dataset = dataset
        self.args = args
        self.dataset_type=dataset_type
    def __getitem__(self, index):
        # breakpoint()

        if self.dataset_type != "PanopticSports":
            try:
                image, w2c, time, std_image = self.dataset[index]
                R,T = w2c
                mask=None
                cxr = 0.0
                cyr = 0.0
                if self.dataset_type == "technicolor":
                    FovX = self.dataset.fov[index//self.dataset.N_frames][0]
                    FovY = self.dataset.fov[index//self.dataset.N_frames][1]
                    cxr, cyr = self.dataset.load_cr(index)
                else:
                    try:
                        FovX = focal2fov(self.dataset.focal[0], image.shape[2])
                        FovY = focal2fov(self.dataset.focal[0], image.shape[1])  
                    except:  # for colmap 
                        FovX = focal2fov(self.dataset.focal[index//self.dataset.N_frames][0], image.shape[2])
                        FovY = focal2fov(self.dataset.focal[index//self.dataset.N_frames][1], image.shape[1])  #  colmap 
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                cxr = caminfo.cxr
                cyr = caminfo.cyr
                time = caminfo.time
                mask = caminfo.mask
                std_image = None
            return Camera(colmap_id=index,R=R,T=T,FoVx=FovX,FoVy=FovY,image=image,gt_alpha_mask=None, 
                              image_name=f"{index}",uid=index, std_image = std_image, data_device=torch.device("cuda"),time=time,
                              mask=mask, cxr=cxr, cyr=cyr)
        else:
            return self.dataset[index]
    def __len__(self):
        
        return len(self.dataset)


class WarpingDataset(Dataset):
    def __init__(self, key_views, key_times, views, gaussians, gaussians_aux, cani_gaussian, pipeline, background, cam_type, model_path, reorder_mask, person_mask):
        self.key_views = key_views
        self.key_times = key_times
        self.views = views
        self.gaussians = gaussians
        self.gaussians_aux = gaussians_aux
        self.cani_gaussian = cani_gaussian
        self.pipeline = pipeline
        self.background = background
        self.cam_type = cam_type
        self.model_path = model_path
        self.reorder_mask = reorder_mask
        self.person_mask = person_mask
        self.frame_length = int(len(views) / len(views.dataset.poses))
        self.read_meta()
    
    def read_meta(self):
        self.uncertainty_masks = {}
        # self.binary_masks = {}
        # self.uncertain_maps = {}
        self.warped_imgs = {}
        self.origin_renders = {}
        self.motion_changes = {}
        self.first_uncertain_mask = {}
        pre_imgs = {}
        gs_mask = self.reorder_mask.float()
        if self.person_mask is not None:
            person_mask = self.person_mask.float()
        else:
            person_mask = None
        pre_xyz = self.gaussians.get_xyz
        
        for cam_id in self.key_views:
            pre_view = self.views[cam_id * self.frame_length]
            rendering = render(pre_view, self.gaussians, self.pipeline, self.background, stage="coarse", cam_type=self.cam_type)["render"]
            pre_imgs[cam_id] = rendering.detach()
    
        progress_bar = tqdm(range(len(self.key_times)*len(self.key_views)), desc="Loading data")
        grad_mask = torch.zeros_like(self.gaussians._opacity[:, 0], dtype=torch.bool)
        
        render_grad_path = os.path.join(self.model_path, "video/ours_20000/ot/render_grads")
        warped_grad_path = os.path.join(self.model_path, "video/ours_20000/ot/warped_grads")
        os.makedirs(render_grad_path, exist_ok=True)
        os.makedirs(warped_grad_path, exist_ok=True)
        for t in self.key_times:
            motion_change = torch.load(os.path.join(self.model_path, "edit_perframe_gaussians_ot", '{0:05d}'.format(t) + '.pt'))
            dx = motion_change['dx'].to(self.gaussians._xyz.device)
            ds = motion_change['ds'].to(self.gaussians._scaling.device)
            dr = motion_change['dr'].to(self.gaussians._rotation.device)
            self.motion_changes[t] = motion_change
            
            weights = torch.zeros_like(self.gaussians._opacity)
            weights_cnt = torch.zeros_like(self.gaussians._opacity, dtype=torch.int32)
            
            for cam_id in self.key_views:
                pre_view = self.views[cam_id * self.frame_length]
                view = self.views[cam_id * self.frame_length + t]
                
                render_pkg = render(view, self.gaussians, self.pipeline, self.background, stage="coarse", cam_type=self.cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr, gs_mask=gs_mask, pre_xyz=pre_xyz, prev_viewpoint=pre_view, render_uncertain=True)
                if person_mask is not None: 
                    render_pkg2 = render(view, self.cani_gaussian, self.pipeline, self.background, stage="fine", cam_type=self.cam_type, gs_mask=person_mask)
                    mask = render_pkg2["mask"]
                    bool_mask = mask > 0.3
                    binary_mask = bool_mask.float()
                else:
                    mask = render_pkg["mask"]
                    bool_mask = mask > 0.3
                    binary_mask = bool_mask.float()
                # self.binary_masks[cam_id * self.frame_length + t] = binary_mask.detach().cpu()
                
                uncertain_map = render_pkg["uncertainty"].detach()
                # self.uncertain_maps[cam_id * self.frame_length + t] = uncertain_map.cpu()
                
                uncertain_mean = (uncertain_map * binary_mask).sum() / binary_mask.sum()
                uncertain_mask = torch.logical_and((uncertain_map > 0.3*uncertain_mean), bool_mask)
                # uncertain_mask = bool_mask

                # if t == 1:
                #     self.first_uncertain_mask[cam_id] = uncertain_mask
                # if cam_id in self.first_uncertain_mask:
                #     uncertain_mask = torch.where(torch.logical_or(uncertain_mask, self.first_uncertain_mask[cam_id]), False, bool_mask)
                # else:
                #     uncertain_mask = torch.where(uncertain_mask, False, bool_mask)
            
                # if t == 11:
                #     self.first_uncertain_mask[cam_id] = bool_mask.detach().cpu()  # 移到CPU
                # if cam_id in self.first_uncertain_mask:
                #     first_mask = self.first_uncertain_mask[cam_id].to(bool_mask.device)
                #     uncertain_mask = torch.logical_or(bool_mask, first_mask)
                # else:
                #     uncertain_mask = bool_mask
                # uncertain_mask = ~uncertain_mask
                
                self.uncertainty_masks[cam_id * self.frame_length + t] = uncertain_mask.detach()

                # self.gaussians.apply_weights(view, weights, weights_cnt, uncertain_mask.float(), dx, ds, dr)

                optical_flow = render_pkg["optical_flow"]
                optical_flow = optical_flow.permute(1,2,0)
                optical_flow = optical_flow[..., :2]
                self.warped_imgs[cam_id * self.frame_length + t] = warp_flow(pre_imgs[cam_id], optical_flow).detach()

                origin_render = render(view, self.gaussians_aux, self.pipeline, self.background, stage="coarse", cam_type=self.cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr)["render"]
                self.origin_renders[cam_id * self.frame_length + t] = origin_render.detach()
                del render_pkg
                if person_mask is not None:
                    del render_pkg2
                progress_bar.update(1)
                torch.cuda.empty_cache()

            # weights /= weights_cnt + 1e-7
            # selected_mask = weights > 0.3
            # selected_mask = selected_mask[:, 0]
            # dyn_mask = torch.logical_and(selected_mask, self.reorder_mask)
            # grad_mask = torch.logical_or(grad_mask, dyn_mask)
            # # grad_mask = dyn_mask
            
        
            for cam_id in self.key_views:
                # view = self.views[cam_id * self.frame_length + t]
                # render_grad = render(view, self.gaussians, self.pipeline, self.background, stage="coarse", cam_type=self.cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr, gs_mask=grad_mask.float())["mask"]
                # render_grad_mask = render_grad > 0.5
                # self.uncertainty_masks[cam_id * self.frame_length + t] = render_grad_mask.detach()
                if cam_id == 0:
                    render_grad_mask = self.uncertainty_masks[cam_id * self.frame_length + t]
                    warp_img = self.warped_imgs[cam_id * self.frame_length + t]
                    torchvision.utils.save_image(255*render_grad_mask.float(), os.path.join(render_grad_path, '{0:05d}'.format(t) + ".png"))
                    torchvision.utils.save_image(warp_img*render_grad_mask.float(), os.path.join(warped_grad_path, '{0:05d}'.format(t) + ".png"))
        progress_bar.close()
    
    def __len__(self):
        return len(self.key_times) * len(self.key_views)
    
    def __getitem__(self, idx):
        t_idx = idx // len(self.key_views)
        cam_idx = idx % len(self.key_views)
        t = self.key_times[t_idx]
        cam_id = self.key_views[cam_idx]
        return {
            # 't': t,
            'view_id': cam_id * self.frame_length + t,
            # 'origin_render': self.origin_renders[cam_id * self.frame_length + t],
            # 'warped_img': self.warped_imgs[cam_id * self.frame_length + t],
            # 'uncertain_mask': self.uncertainty_masks[cam_id * self.frame_length + t],
            'dx': self.motion_changes[t]['dx'],
            'ds': self.motion_changes[t]['ds'],
            'dr': self.motion_changes[t]['dr']
        }