import imageio
import glob
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
from torch.utils.data import DataLoader
from scene import Scene
import os
import sys
import cv2
from PIL import Image
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from utils.image_utils import warp_flow, psnr
from utils.loss_utils import l1_loss, l2_loss, ssim
from utils.sh_utils import eval_sh
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams,OptimizationParams 
from scene.gaussian_model import GaussianModel
from scene.dataset import WarpingDataset
from time import time
# import flow_vis_torch
from scipy.spatial.transform import Rotation
import threading
import concurrent.futures

def visualize_camera_network(cameras, selected_views, graph, save_path="/gpfsdata/home/chenshifeng/job/swift4d/output/dynerf/sear_steak_erank/select_views.png"):
    positions = torch.stack([cam.camera_center for cam in cameras]).detach().cpu().numpy()
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)
    actual_nodes = list(graph.nodes())
    pos_2d = {i: (positions[i, 0], positions[i, 1]) for i in actual_nodes}
    nx.draw_networkx_edges(graph, pos_2d, alpha=0.3, edge_color='gray', ax=ax)
    node_colors = ['red' if i in selected_views else 'lightblue' for i in actual_nodes]
    node_sizes = [100 if i in selected_views else 50 for i in actual_nodes]
    nx.draw_networkx_nodes(graph, pos_2d, nodelist=actual_nodes, 
                          node_color=node_colors, node_size=node_sizes, alpha=0.8, ax=ax)
    nx.draw_networkx_labels(graph, pos_2d, font_size=8, ax=ax)
    ax.set_title(f'Camera Overlap Graph (Selected: {selected_views})')
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_aspect('equal')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def extract_camera_features(cameras):
    positions = torch.stack([cam.camera_center for cam in cameras]).detach().cpu().numpy()
    features = []
    for i, cam in enumerate(cameras):
        position = positions[i]
        quaternion = Rotation.from_matrix(cam.R).as_quat()
        fov= np.array([cam.FoVx, cam.FoVy])
        position_norm = position / (np.linalg.norm(position) + 1e-8)
        quaternion_norm = quaternion / (np.linalg.norm(quaternion) + 1e-8)
        fov_norm = fov / 180
        feature = np.concatenate([position_norm, quaternion_norm, fov_norm])
        features.append(feature)
    
    return features

def quaternion_distance(q1, q2):
    q1 = q1 / (np.linalg.norm(q1) + 1e-8)
    q2 = q2 / (np.linalg.norm(q2) + 1e-8)
    dot_product = np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0)
    return 2 * np.arccos(dot_product)

def camera_similarity(feat1, feat2, weights=None):
    if weights is None:
        weights = {'position': 1.0, 'orientation': 1.0, 'fov': 1.0}
    pos1, quat1, fov1 = feat1[:3], feat1[3:7], feat1[7:9]
    pos2, quat2, fov2 = feat2[:3], feat2[3:7], feat2[7:9]
    pos_dist = np.linalg.norm(pos1 - pos2)
    ori_dist = quaternion_distance(quat1, quat2) / np.pi
    fov_dist = np.linalg.norm(fov1 - fov2)
    total_dist = (weights['position'] * pos_dist + 
                  weights['orientation'] * ori_dist + 
                  weights['fov'] * fov_dist)
    
    return np.exp(-total_dist)


def maximal_independent_views(cameras, overlap_threshold=0.3, max_views=None, coverage_weight=0.5):
    n_cameras = len(cameras)
    features = extract_camera_features(cameras)
    
    similarity_matrix = np.zeros((n_cameras, n_cameras))
    for i in range(n_cameras):
        for j in range(i + 1, n_cameras):
            sim = camera_similarity(features[i], features[j])
            similarity_matrix[i, j] = similarity_matrix[j, i] = sim
    
    G = nx.Graph()
    G.add_nodes_from(range(n_cameras))
    edges = [(i, j) for i in range(n_cameras) for j in range(i + 1, n_cameras) 
             if similarity_matrix[i, j] > overlap_threshold]
    G.add_edges_from(edges)
    positions = np.array([features[i][:3] for i in range(n_cameras)])
    
    def compute_cover_score(selected_nodes, candidate_node):
        if not selected_nodes:
            return 1.0
        min_dist = min(np.linalg.norm(positions[candidate_node] - positions[node]) 
                      for node in selected_nodes)
        return min_dist
    
    def compute_indep_score(G, selected_nodes, candidate_node):
        conflicts = sum(1 for node in selected_nodes if G.has_edge(candidate_node, node))
        return 1.0 / (1.0 + conflicts)
    
    selected_views = []
    remaining_nodes = set(range(n_cameras))
    while remaining_nodes and (max_views is None or len(selected_views) < max_views):
        best_node = None
        best_score = -1
        for candidate in remaining_nodes:
            if any(G.has_edge(candidate, selected) for selected in selected_views):
                continue
            coverage_score = compute_cover_score(selected_views, candidate)
            independence_score = compute_indep_score(G, selected_views, candidate)
            total_score = (1 - coverage_weight) * independence_score + coverage_weight * coverage_score
            if total_score > best_score:
                best_score = total_score
                best_node = candidate
        if best_node is not None:
            selected_views.append(best_node)
            neighbors_to_remove = set(G.neighbors(best_node)) | {best_node}
            remaining_nodes -= neighbors_to_remove
        else:
            break
    
    return list(sorted(selected_views)), similarity_matrix, G


def artifact_based_views_and_frames_selection(model_path, cameras, views, gaussians, dyn_mask):
    shs_view = gaussians.get_features[dyn_mask].transpose(1, 2).view(-1, 3, (gaussians.max_sh_degree+1)**2)
    camera_artifact_scores = []
    means3D = gaussians.get_xyz
    frame_length = int(len(views)/len(views.dataset.poses))
    print("frame_length:", frame_length)
    motion_changes_list = []
    sample_times = []
    for t in range(frame_length):
        # if (t % 20 == 0 and (t >= 11 and t <= 100)) or (t % 20 == 0 and t > 100):
        if (t % 2 == 0):
            sample_times.append(t)
        motion_changes = torch.load(os.path.join(model_path, "edit_perframe_gaussians_ot", '{0:05d}'.format(t) + '.pt'))
        dx = motion_changes['dx'].to(means3D.device)
        motion_changes_list.append(dx)
    
    # frame_artifact_accumulator = torch.zeros(frame_length, device=means3D.device)

    # for c_idx, cam in enumerate(tqdm(cameras, desc="Selecting key views and frames")):
    #     first_view = views[c_idx*frame_length]
        
    #     camera_center_expanded = first_view.camera_center.cuda().repeat(gaussians.get_features[dyn_mask].shape[0], 1)
    #     first_dir = means3D[dyn_mask] - camera_center_expanded
    #     first_dir_normalized = first_dir / first_dir.norm(dim=1, keepdim=True)
    #     first_sh2rgb = eval_sh(gaussians.active_sh_degree, shs_view, first_dir_normalized)
    #     first_colors = torch.clamp_min(first_sh2rgb + 0.5, 0.0)
        
    #     colors_uncertainty_sum = torch.zeros(gaussians.get_features[dyn_mask].shape[0], device=means3D.device)
        
    #     for t in range(frame_length):
    #         dx = motion_changes_list[t]
    #         cur_xyz = means3D + dx
    #         dir_pp = cur_xyz[dyn_mask] - camera_center_expanded
    #         dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
    #         sh2rgb = eval_sh(gaussians.active_sh_degree, shs_view, dir_pp_normalized)
    #         colors = torch.clamp_min(sh2rgb + 0.5, 0.0)
    #         colors_diff = torch.abs(colors - first_colors)
            
    #         frame_colors_uncertainty = colors_diff.mean(dim=1)
    #         num_top_frame = int(0.5 * frame_colors_uncertainty.shape[0])
    #         top_frame_uncertainties, _ = torch.topk(frame_colors_uncertainty, num_top_frame)
    #         frame_artifact_score = top_frame_uncertainties.mean()
    #         frame_artifact_accumulator[t] += frame_artifact_score
            
    #         colors_uncertainty_sum += colors_diff.mean(dim=-1)
            
    #         del dir_pp, dir_pp_normalized, sh2rgb, colors, colors_diff, frame_colors_uncertainty
            
    #     colors_uncertainty = colors_uncertainty_sum / frame_length 
    #     num_top_camera = int(0.3 * colors_uncertainty.shape[0])
    #     top_uncertainties, _ = torch.topk(colors_uncertainty, num_top_camera)
    #     camera_artifact_score = top_uncertainties.mean().item()
    #     camera_artifact_scores.append(camera_artifact_score)
        
    #     del first_dir, first_dir_normalized, first_sh2rgb, first_colors
    #     del colors_uncertainty_sum, colors_uncertainty, camera_center_expanded
        
    #     if c_idx % 5 == 0:
    #         torch.cuda.empty_cache()

    # frame_artifact_scores = (frame_artifact_accumulator / len(cameras)).cpu().tolist()

    # sorted_view_indices = sorted(range(len(camera_artifact_scores)), key=lambda i: camera_artifact_scores[i], reverse=True)
    # # sorted_frame_indices = sorted(range(len(frame_artifact_scores)), key=lambda i: frame_artifact_scores[i], reverse=True)
    
    # selected_views = sorted_view_indices
    selected_views = list(range(len(cameras)))
    # selected_frames = sorted_frame_indices[:int(0.3 * len(sorted_frame_indices))][::5][:20]

    selected_frames = [1]
    # for frame_idx in sorted_frame_indices:
    #     is_far_enough = all(abs(frame_idx - selected) >= 10
    #                        for selected in selected_frames)
        
    #     if is_far_enough:
    #         selected_frames.append(frame_idx)
            
    #     if len(selected_frames) >= 20:
    #         break
    

    # key_times = sorted(list(set(selected_frames + sample_times)), reverse=True)
    key_times = sorted(list(set(selected_frames + sample_times)))
    
    return selected_views, key_times



def select_key_views_and_times(model_path, scene, gaussians, pipeline, background, cam_type, iteration):
    edit_mask = torch.load(os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))
    sort_indices = torch.argsort((~edit_mask).int())
    dyn_mask = edit_mask[sort_indices] 

    train_views = scene.getTrainCameras()
    frame_length = int(len(train_views)/len(train_views.dataset.poses))
    timestamp = 0
    if timestamp > (frame_length-1):
        raise IndexError("input timestamp bigger than total timestamp.")
    cams = [train_views[i*frame_length+timestamp] for i in range(len(train_views.dataset.poses))]
    # max_indep_views, similarity_matrix, graph = maximal_independent_views(cams, overlap_threshold=0.3)
    # print("indep_views views: ", max_indep_views)
    max_arti_views, key_times = artifact_based_views_and_frames_selection(model_path, cams, train_views, gaussians, dyn_mask)
    print("max_views views: ", max_arti_views)
    # combined_views = list(set(max_indep_views + max_arti_views))
    print("key timestamp: ", key_times)
    # visualize_camera_network(cams, max_arti_views, graph)
    return max_arti_views, key_times

    
def train_warping(key_views, key_times, opt, model_path, load_iteration, views, gaussians, gaussians_aux, cani_gaussian, pipeline, background, cam_type, reorder_mask, person_mask, render_type="ot"):
    gaussians.train_warping_setup(opt)
    gaussians.set_mask(reorder_mask)
    gaussians.apply_grad_mask(reorder_mask)

    dataset = WarpingDataset(
        key_views=key_views,
        key_times=key_times,
        views=views,
        gaussians=gaussians,
        gaussians_aux=gaussians_aux,
        cani_gaussian=cani_gaussian,
        pipeline=pipeline,
        background=background,
        cam_type=cam_type,
        model_path=model_path,
        reorder_mask=reorder_mask,
        person_mask = person_mask
    )
    torch.cuda.empty_cache()
    # sys.exit(0)

    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, pin_memory=True, drop_last=False)
    
    epochs = 100
    iteration = 0
    total_batches = len(dataloader) * epochs
    progress_bar = tqdm(range(total_batches), desc="Training process")
    
    for epoch in range(epochs):
        for batch_idx, batch in enumerate(dataloader):
            batch_gpu = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch_gpu[key] = value.cuda(non_blocking=True)
                else:
                    batch_gpu[key] = value
            batch_size = len(batch_gpu['view_id'])
            total_loss = 0
            total_psnr = 0
            for i in range(batch_size):
                gaussians.update_learning_rate_finetune(iteration)
                iteration += 1
                
                # t = batch_gpu['t'][i].item()
                view_id = batch_gpu['view_id'][i].item()
                # origin_render = batch_gpu['origin_render'][i]
                # warped_img = batch_gpu['warped_img'][i]
                # uncertain_mask = batch_gpu['uncertain_mask'][i].float()
                dx = batch_gpu['dx'][i]
                ds = batch_gpu['ds'][i]
                dr = batch_gpu['dr'][i]
                origin_render = dataset.origin_renders[view_id]
                warped_img = dataset.warped_imgs[view_id]
                uncertain_mask = dataset.uncertainty_masks[view_id].float()

                view = views[view_id]
                render_dict = render(view, gaussians, pipeline, background, stage="coarse", cam_type=cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr)
                render_img = render_dict["render"]
                
                foreground_loss = 0.8 * l1_loss(render_img * uncertain_mask, warped_img * uncertain_mask) + \
                                 0.2 * (1.0 - ssim(render_img * uncertain_mask, warped_img * uncertain_mask))
                background_loss = l1_loss(render_img * (1 - uncertain_mask), origin_render * (1 - uncertain_mask))
                total_loss += 0.5*foreground_loss + 0.5*background_loss
                
                with torch.no_grad():
                    psnr_ = psnr(render_img * uncertain_mask, warped_img * uncertain_mask).mean().double()
                    total_psnr += psnr_
            
            avg_loss = total_loss / batch_size
            avg_psnr = total_psnr / batch_size
            
            avg_loss.backward()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            
            if (batch_idx + 1) % 5 == 0:
                progress_bar.set_postfix({"Loss": f"{avg_loss.item():.5f}", "PSNR": f"{avg_psnr:.2f}"})
            progress_bar.update(1)
    
    progress_bar.close()
    
    save_path = os.path.join(model_path, "point_cloud", "iteration_{}".format(load_iteration), "edit_points_refine.ply")
    gaussians.save_ply(save_path)
    torch.cuda.empty_cache()
       
        
def train_sets(opt , dataset : ModelParams, hyperparam, iteration : int, pipeline : PipelineParams):
    gaussians = GaussianModel(dataset.sh_degree, hyperparam, opt)
    gaussians_aux = GaussianModel(dataset.sh_degree, hyperparam, opt)
    cani_gaussian = GaussianModel(dataset.sh_degree, hyperparam, opt)
    scene = Scene(dataset, cani_gaussian , load_iteration=iteration, shuffle=False)
    cam_type=scene.dataset_type
    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    train_views = scene.getTrainCameras()
    test_views = scene.getTestCameras()
    gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_reorder.ply"))
    gaussians_aux.load_ply(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_reorder.ply"))

    edit_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_mask.pt"))
    # sort_indices = torch.argsort((~edit_mask).int())
    # reorder_mask = edit_mask[sort_indices].cuda()

    src_dyn_mask= (cani_gaussian.get_dynamic > cani_gaussian.dynamic_thro ).squeeze(1)
    source_mask = torch.load(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "gs_mask.pt"))
    sort_indices = torch.argsort((~edit_mask).int())
    edit_mask = edit_mask[sort_indices] 
    reorder_mask = edit_mask.cuda()
    # new_dyn_mask = torch.cat([
    #     edit_mask[edit_mask],  
    #     src_dyn_mask[~source_mask]
    # ], dim=0)
    # reorder_mask = new_dyn_mask.cuda()

    file_path = os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "person.pt")
    if os.path.exists(file_path):
        person_mask = torch.load(file_path).cuda()
        print("load precise mask!")
    else:
        person_mask = None

    key_views, key_times = select_key_views_and_times(dataset.model_path, scene, gaussians, pipeline, background, cam_type, iteration)
    train_warping(key_views, key_times, opt, dataset.model_path, scene.loaded_iter, train_views, gaussians, gaussians_aux, cani_gaussian, pipeline, background, cam_type, reorder_mask, person_mask)
    
    # gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "edit_points_refine.ply"))
    render_path = os.path.join(dataset.model_path, "video", "ours_{}".format(iteration), "ot", "refine_renders")
    makedirs(render_path, exist_ok=True)
    for t, view in enumerate(tqdm(test_views, desc="Rendering progress")):
        motion_changes = torch.load(os.path.join(dataset.model_path, "edit_perframe_gaussians_ot", '{0:05d}'.format(t) + '.pt'))
        dx = motion_changes['dx'].to(gaussians._xyz.device)
        ds = motion_changes['ds'].to(gaussians._scaling.device)
        dr = motion_changes['dr'].to(gaussians._rotation.device)
        rendering = render(view, gaussians, pipeline, background, stage="coarse", cam_type=cam_type, delta_xyz=dx, delta_scales=ds, delta_rotation=dr)["render"]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(t) + ".png"))
    image_files = sorted(glob.glob(os.path.join(render_path, "*.png")))
    video_frames = []
    for img_file in image_files:
        img = imageio.imread(img_file)
        video_frames.append(img)
    imageio.mimwrite(os.path.join(dataset.model_path, "video", "ours_{}".format(iteration), "ot", "edit_refine.mp4"), 
                    video_frames, fps=15)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Finetuning script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    op = OptimizationParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    print("Finetuning " , args.model_path)
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    train_sets(op.extract(args),  model.extract(args), hyperparam.extract(args), args.iteration, pipeline.extract(args))