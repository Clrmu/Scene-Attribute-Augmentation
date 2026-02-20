import imageio
import glob
import numpy as np
import torch
from scene import Scene
import os
import sys
import cv2
from PIL import Image
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render, render_origin
import torchvision
from utils.general_utils import safe_state
from utils.image_utils import warp_flow
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams,OptimizationParams 
from scene.gaussian_model import GaussianModel
from time import time
# import flow_vis_torch
# import torch.multiprocessing as mp
import threading
import concurrent.futures
def multithread_write(image_list, path, save_type=None):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)
    def write_image(image, count, path, save_type=None):
        try:
            if save_type == "flow":
                torchvision.utils.save_image(image, os.path.join(path, '{0:05d}'.format(count) + ".png"), normalize=True)
            elif save_type == "flow_pt":
                torch.save(image, os.path.join(path, '{0:05d}'.format(count) + ".pt"))
            elif save_type == "mask_binary":
                torch.save(image, os.path.join(path, '{0:05d}'.format(count) + ".pt"))
            else:
                torchvision.utils.save_image(image, os.path.join(path, '{0:05d}'.format(count) + ".png"))
            return count, True
        except:
            return count, False
        
    tasks = []
    for index, image in enumerate(image_list):
        tasks.append(executor.submit(write_image, image, index, path, save_type))
    executor.shutdown()
    for index, status in enumerate(tasks):
        if status == False:
            write_image(image_list[index], index, path, save_type)
    
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)

def render_set(model_path, name, iteration, views, gaussians, gaussians_aux, pipeline, background, cam_type, render_type="ot"):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "reorder_renders_video")
    # depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "test_depths")
    mask_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "masks_vis")
    # mask_binary_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "test_masks_binary")
    flow_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "flows_vis")
    # flow_pt_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "test_flows_pt")
    warp_imgs_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "warped_imgs")
    uncertainty_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "uncertainty")
    uncertainty_mask_path = os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "uncertainty_mask")
    makedirs(render_path, exist_ok=True)
    # makedirs(depth_path, exist_ok=True)
    makedirs(mask_path, exist_ok=True)
    # makedirs(mask_binary_path, exist_ok=True)
    makedirs(flow_path, exist_ok=True)
    # makedirs(flow_pt_path, exist_ok=True)
    makedirs(warp_imgs_path, exist_ok=True)
    makedirs(uncertainty_path, exist_ok=True)
    makedirs(uncertainty_mask_path, exist_ok=True)

    render_list = []
    # depth_images = []
    # depth_list = []
    mask_list = []
    # mask_binary_list = []
    # flow_list = []
    # flow_pt_list = []
    uncertainty_list = []
    warped_imgs = []
    uncertainty_masks = []
    edit_mask = torch.load(os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))
    # sort_indices = torch.argsort((~edit_mask).int())
    # reorder_mask = (edit_mask[sort_indices]).float()

    src_dyn_mask= (gaussians_aux.get_dynamic > gaussians_aux.dynamic_thro ).squeeze(1)
    source_mask = torch.load(os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
    sort_indices = torch.argsort((~edit_mask).int())
    edit_mask = edit_mask[sort_indices] 
    reorder_mask = edit_mask.float()
    # new_dyn_mask = torch.cat([
    #     edit_mask[edit_mask],  
    #     src_dyn_mask[~source_mask]
    # ], dim=0)
    # reorder_mask = new_dyn_mask.float()


    
    
    file_path = os.path.join(os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
    person_mask = None
    if os.path.exists(file_path):
        person_mask = torch.load(file_path).float()
        print("load precise mask!")


    pre_view = views[0]
    pre_xyz = gaussians.get_xyz
    pre_img = None
    count=0
    first_uncertain_mask = None
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        # if idx >= 10 and idx < 50:
        if idx == -1:
            for i in range(11):
                motion_changes = torch.load(os.path.join(model_path, "edit_perframe_gaussians_" + render_type, '{0:05d}'.format(idx) + '.pt'))
                dx = motion_changes['dx'].to(gaussians._xyz.device)
                ds = motion_changes['ds'].to(gaussians._scaling.device)
                dr = motion_changes['dr'].to(gaussians._rotation.device)
                render_pkg = render(view, gaussians, pipeline, background, stage="coarse", cam_type=cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr, gs_mask=reorder_mask, pre_xyz=pre_xyz, prev_viewpoint=pre_view, render_uncertain=True)
                # if person_mask is not None:
                #     render_pkg2 = render(view, gaussians_aux, pipeline, background, stage="fine", cam_type=cam_type, gs_mask=person_mask)
                rendering = render_pkg["render"]
                render_list.append(rendering)
            pre_img = rendering
        else:
            motion_changes = torch.load(os.path.join(model_path, "edit_perframe_gaussians_" + render_type, '{0:05d}'.format(idx) + '.pt'))
            dx = motion_changes['dx'].to(gaussians._xyz.device)
            ds = motion_changes['ds'].to(gaussians._scaling.device)
            dr = motion_changes['dr'].to(gaussians._rotation.device)
            render_pkg = render(view, gaussians, pipeline, background, stage="coarse", cam_type=cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr, gs_mask=reorder_mask, pre_xyz=pre_xyz, prev_viewpoint=pre_view, render_uncertain=True)
            if person_mask is not None:
                render_pkg2 = render(view, gaussians_aux, pipeline, background, stage="fine", cam_type=cam_type, gs_mask=person_mask)
            rendering = render_pkg["render"]
            if idx == 0:
                pre_img = rendering
            # depth = render_pkg["depth"]
            # depth = depth / (depth.max() + 1e-5)

            uncertainty_map = render_pkg["uncertainty"]
            uncertainty_map = uncertainty_map / (uncertainty_map.max() + 1e-5)

            mask = render_pkg2["mask"]
            mask = torch.norm(mask, dim=0)
            bool_mask = mask > 0.3
            binary_mask = bool_mask.float()
            mask_vis = binary_mask * 255

            uncertainty_mean = (uncertainty_map * binary_mask).sum() / binary_mask.sum()
            uncertainty_mask = torch.logical_and((uncertainty_map > 0.3*uncertainty_mean), bool_mask)
        
            # if idx == 1:
            #     first_uncertain_mask = uncertainty_mask
            # if first_uncertain_mask is not None:
            #     # bool_mask = torch.logical_xor(bool_mask, torch.logical_or(uncertainty_mask, first_uncertain_mask))
            #     bool_mask = torch.where(torch.logical_or(uncertainty_mask, first_uncertain_mask), False, bool_mask)
            # else:
            #     # bool_mask = torch.logical_xor(bool_mask, uncertainty_mask)
            #     bool_mask = torch.where(uncertainty_mask, False, bool_mask)
            
            # if idx == 1:
            #     first_uncertain_mask = bool_mask
            # if first_uncertain_mask is not None:
            #     bool_mask = torch.logical_or(bool_mask, first_uncertain_mask)
            
            optical_flow = render_pkg["optical_flow"]
            optical_flow = optical_flow.permute(1,2,0)
            optical_flow = optical_flow[..., :2]
            # optical_rgb = (flow_vis_torch.flow_to_color(optical_flow.permute(2, 0, 1))).float()  # (2, h, w)

            warped_img = warp_flow(pre_img, optical_flow)

            render_list.append(rendering)
            # depth_list.append(depth)
            # mask_binary_list.append(binary_mask)
            mask_list.append(mask_vis)
            # flow_pt_list.append(optical_flow)
            # flow_list.append(optical_rgb)
            warped_imgs.append(warped_img*(uncertainty_mask))
            uncertainty_list.append(uncertainty_map)
            uncertainty_masks.append(255*uncertainty_mask.float())

    multithread_write(render_list, render_path)
    # multithread_write(depth_list, depth_path)
    multithread_write(mask_list, mask_path)
    # multithread_write(mask_binary_list, mask_binary_path, save_type="mask_binary")
    # multithread_write(flow_list, flow_path, save_type="flow")
    # multithread_write(flow_pt_list, flow_pt_path, save_type="flow_pt")
    multithread_write(warped_imgs, warp_imgs_path)
    multithread_write(uncertainty_list, uncertainty_path)
    multithread_write(uncertainty_masks, uncertainty_mask_path)

    image_files = sorted(glob.glob(os.path.join(render_path, "*.png")))
    video_frames = []
    for img_file in image_files:
        img = imageio.imread(img_file)
        video_frames.append(img)
    imageio.mimwrite(os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "edit_reorder_video.mp4"), 
                    video_frames, fps=15)

    # depth_files = sorted(glob.glob(os.path.join(depth_path, "*.png")))
    # depth_frames = []
    # for depth_file in depth_files:
    #     depth_img = imageio.imread(depth_file)
    #     depth_frames.append(depth_img)
    # imageio.mimwrite(os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "depth_test_" + render_type + ".mp4"), 
    #                 depth_frames, fps=30)

    # flow_files = sorted(glob.glob(os.path.join(flow_path, "*.png")))
    # flow_frames = []
    # for flow_file in flow_files:
    #     flow_img = imageio.imread(flow_file)
    #     flow_frames.append(flow_img)
    # imageio.mimwrite(os.path.join(model_path, name, "ours_{}".format(iteration), render_type, "flow_test_" + render_type + ".mp4"), 
    #                 flow_frames, fps=30)

    
def render_sets( opt , dataset : ModelParams, hyperparam, iteration : int, pipeline : PipelineParams):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hyperparam, opt)
        gaussians_aux = GaussianModel(dataset.sh_degree, hyperparam, opt)
        scene = Scene(dataset, gaussians_aux, load_iteration=iteration, shuffle=False)
        cam_type=scene.dataset_type
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        all_gaussians = []
        viewpoint_stack = scene.getTrainCameras()

        cam_idx = 0 # 0, 9 ;
        timestamp = 0
        canonical_views = None
        frame_length = 300
        # if scene.dataset_type == "dynerf":
        #     frame_length = int(len(viewpoint_stack)/len(viewpoint_stack.dataset.poses))
        #     print('frame_length:', frame_length)
        if timestamp > frame_length:
            raise IndexError("input timestamp bigger than total timestamp.")
            # print("select index:",[i*frame_length+timestamp for i in range(len(viewpoint_stack.dataset.poses))])
        # canonical_views = [viewpoint_stack[i*frame_length+timestamp] for i in range(len(viewpoint_stack.dataset.poses))]
        canonical_views = [viewpoint_stack[i] for i in range(cam_idx*frame_length, (cam_idx+1)*frame_length)]
        
        # views = canonical_views
        # views = scene.getVideoCameras()
        views = scene.getTestCameras()
        gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_reorder.ply"))
        gaussians_aux.load_ply(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"))
        render_set(dataset.model_path,"video",scene.loaded_iter,views,gaussians, gaussians_aux, pipeline,background,cam_type)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Rendering script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    op = OptimizationParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    print("Rendering " , args.model_path)
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    render_sets(op.extract(args),  model.extract(args), hyperparam.extract(args), args.iteration, pipeline.extract(args))