This project focuses on expanding scene attributes.

## Installation

```shell
conda create -n edit_system python=3.8
conda activate edit_system

# [Optional] install CUDA 11.7
conda install cuda -c nvidia/label/cuda-11.7.0

# install pytorch
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia

# install dependencies
pip install ./src/gaussiansplatting/submodules/diff-gaussian-rasterization
pip install ./src/gaussiansplatting/submodules/simple-knn
```

### Data Preparation

Download edited results from [output](https://bhpan.buaa.edu.cn/link/AAE2666B7DF73D4484B96FB7BE8BFE5620).

## Running

Take the color augmentation of a toy dozer as an example, the original scene can be found in ```output/dozer_color/kitchen_origin.mp4```. By executing ```bash test_color.sh```, the color augmentation result will be saved in the ```output/dozer_color/test``` folder. The execution process for other attribute augmentations is similar.
