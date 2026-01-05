"""
Patch数据集模块

实现用于训练和推理的patch数据集加载器。
"""

import os
import random
import math
import logging
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import (Dataset, DataLoader, IterableDataset, Subset, 
                              DistributedSampler, RandomSampler, SequentialSampler, BatchSampler)
from typing import Dict, List, Tuple, Optional, Union, Any, Callable, Iterable
import h5py
import json
from tqdm import tqdm
from .forward import local_backproj_sqrtI
from .complex import to_2ch, complex_rms

class DataPreprocessor:
    def __init__(self,
        root_path: str,
        extensions: tuple = ('.h5',),
        max_files: int = 5,
        num_frames_every_batch: int = 4,
        use_spatial_parallel: bool = True
    ):
        self.root_path = root_path
        self.extensions = extensions
        self.max_files = max_files
        self.num_frames_every_batch = num_frames_every_batch
        self.use_spatial_parallel = use_spatial_parallel

        self.data_files = []
        for i, n in enumerate(os.listdir(root_path)):
            if n.endswith(extensions):
                self.data_files.append(n)
            if i >= max_files - 1:
                break
        
        self.frames_per_file = {}
        self.pad_frames_per_file = {}
        self.batch_num_per_file = {}

        self.process_all_files()

        #print(self.data_files)
        self.total_files = len(self.data_files)
        self.total_frames = sum(self.frames_per_file.values())
        self.total_batches = sum(self.batch_num_per_file.values())

        print("\nPreprocessing completed!")
        print(f"Total files processed: {self.total_files}")
        print(f"Total frames: {self.total_frames}")
        print(f"Total batches: {self.total_batches}")

        self.every_data_frames_num = self.frames_per_file
        self.every_data_pad_frames_num = self.pad_frames_per_file
        self.every_data_batch_num = self.batch_num_per_file
        self.cumsum_frames = [0]
        print(self.frames_per_file)
        for i, n in enumerate(self.frames_per_file.values()):
            if self.use_spatial_parallel:
                self.cumsum_frames.append(self.cumsum_frames[-1] + n)
            else:
                self.cumsum_frames.append(self.cumsum_frames[-1] + n - self.num_frames_every_batch + 1)
        print(self.cumsum_frames)

    def process_file(self, file_name: str):
        """Process a single file in-place."""
        file_path = os.path.join(self.root_path, file_name)
        dist_inited = torch.distributed.is_initialized()
        this_rank = torch.distributed.get_rank() if dist_inited else 0

        if not dist_inited:
            # 单进程：直接读/写并统计
            with h5py.File(file_path, 'r+') as f:
                num_frames = len(f['data'])
                data_shape = f['data'][f'frame0'].shape
                target_shape = f['target'][f'frame0'].shape
                if 'valid_frames' not in f:
                    pad_frames = self.num_frames_every_batch - (num_frames % self.num_frames_every_batch)
                    if pad_frames == self.num_frames_every_batch:
                        pad_frames = 0
                        f.create_dataset('valid_frames', data=np.ones(num_frames, dtype=bool))
                    if self.use_spatial_parallel:
                        pad_frames = 0
                        f.create_dataset('valid_frames', data=np.ones(num_frames, dtype=bool))
                else:
                    pad_frames = 0

                total_frames = num_frames + pad_frames
                batch_num = total_frames // self.num_frames_every_batch
                self.frames_per_file[file_name] = total_frames
                self.pad_frames_per_file[file_name] = pad_frames
                self.batch_num_per_file[file_name] = batch_num

                if not self.use_spatial_parallel and pad_frames > 0:
                    for i in tqdm(range(pad_frames)):
                        frame_idx = num_frames + i
                        f['data'].create_dataset(f'frame{frame_idx}', data=np.zeros(data_shape, dtype=np.float32))
                        f['target'].create_dataset(f'frame{frame_idx}', data=np.zeros(target_shape, dtype=np.complex64))
                    orig_positions = f['positions']['positions'][()]
                    pad_positions = (-1 * 2 ** 31) * np.ones((pad_frames, orig_positions.shape[1]), dtype=np.int32)
                    positions = np.concatenate([orig_positions, pad_positions], axis=0)
                    if 'positions' in f['positions']:
                        del f['positions']['positions']
                    f['positions'].create_dataset('positions', data=positions.astype(np.int32))
                    valid_frames = np.ones(total_frames, dtype=bool)
                    valid_frames[num_frames:] = False
                    if 'valid_frames' in f:
                        del f['valid_frames']
                    f.create_dataset('valid_frames', data=valid_frames)
            return

        # 分布式：仅 rank0 执行写入；所有 rank 都需要得到一致的统计
        if this_rank == 0:
            with h5py.File(file_path, 'r+') as f:
                num_frames = len(f['data'])
                data_shape = f['data'][f'frame0'].shape
                target_shape = f['target'][f'frame0'].shape
                if 'valid_frames' not in f:
                    pad_frames = self.num_frames_every_batch - (num_frames % self.num_frames_every_batch)
                    if pad_frames == self.num_frames_every_batch:
                        pad_frames = 0
                        f.create_dataset('valid_frames', data=np.ones(num_frames, dtype=bool))
                    if self.use_spatial_parallel:
                        pad_frames = 0
                        f.create_dataset('valid_frames', data=np.ones(num_frames, dtype=bool))
                else:
                    pad_frames = 0

                total_frames = num_frames + pad_frames
                batch_num = total_frames // self.num_frames_every_batch
                self.frames_per_file[file_name] = total_frames
                self.pad_frames_per_file[file_name] = pad_frames
                self.batch_num_per_file[file_name] = batch_num

                if not self.use_spatial_parallel and pad_frames > 0:
                    for i in tqdm(range(pad_frames)):
                        frame_idx = num_frames + i
                        f['data'].create_dataset(f'frame{frame_idx}', data=np.zeros(data_shape, dtype=np.float32))
                        f['target'].create_dataset(f'frame{frame_idx}', data=np.zeros(target_shape, dtype=np.complex64))
                    orig_positions = f['positions']['positions'][()]
                    pad_positions = (-1 * 2 ** 31) * np.ones((pad_frames, orig_positions.shape[1]), dtype=np.int32)
                    positions = np.concatenate([orig_positions, pad_positions], axis=0)
                    if 'positions' in f['positions']:
                        del f['positions']['positions']
                    f['positions'].create_dataset('positions', data=positions.astype(np.int32))
                    valid_frames = np.ones(total_frames, dtype=bool)
                    valid_frames[num_frames:] = False
                    if 'valid_frames' in f:
                        del f['valid_frames']
                    f.create_dataset('valid_frames', data=valid_frames)

        # 同步：保证 rank0 写入完成
        torch.distributed.barrier()

        # 非 rank0 读取统计信息（避免写入竞争）
        if this_rank != 0:
            with h5py.File(file_path, 'r') as f:
                total_frames = len(f['data'])
                if 'valid_frames' in f:
                    valid = np.array(f['valid_frames']).astype(bool)
                    pad_frames = int(total_frames - valid.sum())
                else:
                    pad_frames = 0
                batch_num = total_frames // self.num_frames_every_batch
                self.frames_per_file[file_name] = total_frames
                self.pad_frames_per_file[file_name] = pad_frames
                self.batch_num_per_file[file_name] = batch_num

        # 再同步一次，确保所有 rank 完成统计
        torch.distributed.barrier()
    
    def process_all_files(self):
        """处理所有文件"""
        for file_name in self.data_files:
            self.process_file(file_name)
    
    @classmethod
    def get_indices_kmeans_vali(self, start, size, positions):
        # args:
        # start: 起始索引
        # size: 子数组的大小
        # positions: 二维坐标数组
        indices = []
        dis = []
        pos_start = positions[start]
        for i, pos in enumerate(positions):
            if (pos[0] < 0) or (pos[1] < 0):
                continue
            distance = math.sqrt((pos[0] - pos_start[0]) ** 2 + (pos[1] - pos_start[1]) ** 2)
            dis.append((i, distance))
        # 按照距离从小到大排序
        dis.sort(key=lambda x: x[1])
        # 提取最近的 size 个索引
        for i in range(size):
            indices.append(dis[i][0])
        return indices
    
    @staticmethod
    def get_indices_kmeans_pretrain(start,size,positions,flags):
    # args:
    # start: 起始索引
    # size: 子数组的大小
    # positions: 二维坐标数组
        indices = []
        dis = []
        pos_start = positions[start]
        for i, pos in enumerate(positions):
            distance = math.sqrt((pos[0] - pos_start[0]) ** 2 + (pos[1] - pos_start[1]) ** 2)
            dis.append((i, distance))
    # 按照距离从小到大排序
        dis.sort(key=lambda x: x[1])
    # 提取最近的 size 个索引
        for i in range(len(dis)):
            if flags[dis[i][0]]==0 and len(indices)<size:
                indices.append(dis[i][0])
        return indices
    
    def get_frame_info_kmeans(self, index):
        """获取指定索引对应的文件和帧信息"""
        start_frame = index
        for i, cumsum in enumerate(self.cumsum_frames[1:], 1):
            if start_frame < cumsum:
                file_name = self.data_files[i-1]
                frame_start = start_frame - self.cumsum_frames[i-1]
                return file_name, frame_start, self.cumsum_frames[i]

        # 如果索引超出范围，返回最后一个文件的最后几帧
        file_name = self.data_files[-1]
        original_name = file_name
        frame_start = self.frames_per_file[original_name] - 1
        return file_name, frame_start, frame_start + self.num_frames_every_batch

    def process_single_data_kmeans(self, file_name, start_frame, total_frames):
        """处理单个batch的数据"""
        
        with h5py.File(os.path.join(self.root_path, file_name), 'r') as f:
            probe_label = f['data'].attrs['probe_type']
            new_idx = self.get_indices_kmeans_vali(start_frame, self.num_frames_every_batch, f['positions']['positions'])
            new_idx = sorted(new_idx)
            positions = f['positions']['positions'][new_idx]
            if 'valid_frames' in f:
                valid_frames = f['valid_frames'][new_idx]
            else:
                valid_frames = np.ones(len(new_idx), dtype=bool)

            data = []
            target = []
            frame_idx_list = []

            original_name = file_name
            for i in range(self.num_frames_every_batch):
                frame_idx = new_idx[i]
                if frame_idx >= self.frames_per_file[original_name]:
                    continue

                data.append(f['data'][f'frame{frame_idx}'])
                target.append(f['target'][f'frame{frame_idx}'])
                frame_idx_list.append(frame_idx)

            # 转换为numpy数组
            data = np.array(data)[:, np.newaxis, ...]
            target = np.array(target)[:, np.newaxis, ...]
            positions = np.array(positions)
            frame_idx_list = np.array(frame_idx_list)

            return probe_label, positions.astype(np.int32), data.astype(np.float32), target.astype(np.complex64), frame_idx_list, valid_frames

    def process_single_data(self, file_name, start_frame, total_frames):
        """处理单个batch的数据"""
        with h5py.File(os.path.join(self.root_path, file_name), 'r') as f:
            probe_label = f['data'].attrs['probe_type']
            positions = f['positions']['positions'][start_frame:start_frame + self.num_frames_every_batch]
            valid_frames = f['valid_frames'][start_frame:start_frame + self.num_frames_every_batch]

            data = []
            target = []
            frame_idx_list = []
            
            original_name = file_name
            for i in range(self.num_frames_every_batch):
                frame_idx = start_frame + i
                if frame_idx >= self.frames_per_file[original_name]:
                    continue
                    
                data.append(f['data'][f'frame{frame_idx}'])
                target.append(f['target'][f'frame{frame_idx}'])
                frame_idx_list.append(frame_idx)
                
            # 转换为numpy数组
            data = np.array(data)[:, np.newaxis, ...]
            target = np.array(target)[:, np.newaxis, ...]
            positions = np.array(positions)
            frame_idx_list = np.array(frame_idx_list)
                
            return probe_label, positions.astype(np.int32), data.astype(np.float32), target.astype(np.complex64), frame_idx_list, valid_frames
    
    def get_frame_info(self, index):
        """获取指定索引对应的文件和帧信息"""
        #start_frame = index * self.num_frames_every_batch
        start_frame = index
        for i, cumsum in enumerate(self.cumsum_frames[1:], 1):
            if start_frame < cumsum:
                file_name = self.data_files[i-1]
                frame_start = start_frame - self.cumsum_frames[i-1]
                return file_name, frame_start, self.cumsum_frames[i]
        
        # 如果索引超出范围，返回最后一个文件的最后几帧
        file_name = self.data_files[-1]
        original_name = file_name[len('processed_'):]
        frame_start = self.frames_per_file[original_name] - self.num_frames_every_batch + 1
        return file_name, frame_start, frame_start + self.num_frames_every_batch

    @staticmethod
    def sqrt_op(data):
        """对数据进行开方操作"""
        assert isinstance(data, np.ndarray), 'Input data should be a numpy array'
        return np.sqrt(data)
    
    @staticmethod
    def normalize_op(data):
        """对数据进行归一化操作"""
        assert isinstance(data, np.ndarray), 'Input data should be a numpy array'
        return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)
    
    @staticmethod
    def log_op(data):
        """对数据进行对数操作"""
        assert isinstance(data, np.ndarray), 'Input data should be a numpy array'
        return np.log(data + 1)


class MixedDataLoader:
    def __init__(self, dataloaders: List[DataLoader], mixing_prob: torch.FloatTensor, sync_across_ranks: bool = True):
        """
        Args:
            dataloaders (List[DataLoader]): List of DataLoaders to be mixed.
            mixing_prob (torch.FloatTensor): Probability of each dataloader to be sampled from

        """
        assert len(dataloaders) == mixing_prob.shape[0]
        self.dataloaders = dataloaders
        self.mixing_prob = mixing_prob
        # Iterator state
        self._iter_dls = None
        self._iter_mixing_prob = None
        self.random_generator = torch.Generator()
        self.sync_across_ranks = sync_across_ranks

    def __len__(self):
        return sum([len(d) for d in self.dataloaders])

    def __iter__(self):
        # Synchronize dataloader seeds
        self.random_generator.manual_seed(42)
        self._iter_dls = [iter(loader) for loader in self.dataloaders]
        self._iter_mixing_prob = self.mixing_prob.clone()
        return self

    def __next__(self):
        """
        Sample a dataloader to sample from based on mixing probabilities. If one of the dataloaders is exhausted, we continue sampling from the other loaders until all are exhausted.
        """
        if self._iter_dls is None:
            raise TypeError(f"{type(self).__name__} object is not an iterator")

        while self._iter_mixing_prob.any():  # at least one D-Loader with non-zero prob.
            # 让各 rank 同步选择同一个 dataset_idx，避免分布式步数漂移
            if self.sync_across_ranks and dist.is_initialized():
                # 选择在 rank0 采样索引并广播
                backend = dist.get_backend()
                use_gpu_tensor = backend == 'nccl' and torch.cuda.is_available()
                bcast_device = torch.device('cuda', torch.cuda.current_device()) if use_gpu_tensor else torch.device('cpu')
                if dist.get_rank() == 0:
                    idx_val = self._iter_mixing_prob.multinomial(1, generator=self.random_generator).item()
                    idx_tensor = torch.tensor([idx_val], device=bcast_device, dtype=torch.int64)
                else:
                    idx_tensor = torch.zeros(1, device=bcast_device, dtype=torch.int64)
                dist.broadcast(idx_tensor, src=0)
                dataset_idx = int(idx_tensor.item())
            else:
                dataset_idx = self._iter_mixing_prob.multinomial(
                    1, generator=self.random_generator
                ).item()
            try:
                item = next(self._iter_dls[dataset_idx])
                return item
            except StopIteration:
                # No more iterations for this dataset, set it's mixing probability to zero and try again.
                self._iter_mixing_prob[dataset_idx] = 0
                # 在分布式下，同步这次置零，避免不同 rank 概率状态不一致
                if self.sync_across_ranks and dist.is_initialized():
                    backend = dist.get_backend()
                    use_gpu_tensor = backend == 'nccl' and torch.cuda.is_available()
                    bcast_device = torch.device('cuda', torch.cuda.current_device()) if use_gpu_tensor else torch.device('cpu')
                    prob_tensor = self._iter_mixing_prob.to(device=bcast_device)
                    dist.broadcast(prob_tensor, src=0)
                    self._iter_mixing_prob = prob_tensor.cpu()
            except Exception as e:
                # log and raise any other unexpected error.
                logging.error(e)
                raise e

        # Exhausted all iterators
        raise StopIteration


class TorchTrainMixedDataset:
    def __init__(
        self,
        datasets: List[Dataset],
        batch_sizes: List[int],
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        phases_per_epoch: int = 1,
        dataset_prob: Optional[List[float]] = None,
    ) -> None:
        """
        Args:
            datasets (List[Dataset]): List of Datasets to be mixed.
            batch_sizes (List[int]): Batch sizes for each dataset in the list.
            num_workers (int): Number of workers per dataloader.
            shuffle (bool): Whether or not to shuffle data.
            pin_memory (bool): If True, use pinned memory when loading tensors from disk.
            drop_last (bool): Whether or not to drop the last batch of data.
            collate_fn (Callable): Function to merge a list of samples into a mini-batch.
            worker_init_fn (Callable): Function to init each dataloader worker.
            phases_per_epoch (int): Number of phases per epoch.
            dataset_prob (List[float]): Probability of choosing the dataloader to sample from. Should sum to 1.0
        """

        self.datasets = datasets
        self.batch_sizes = batch_sizes
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        assert len(self.datasets) > 0
        for dataset in self.datasets:
            assert not isinstance(dataset, IterableDataset), "Not supported"
            # `RepeatFactorWrapper` requires calling set_epoch first to get its length
            self._set_dataset_epoch(dataset, 0)
        self.phases_per_epoch = phases_per_epoch
        self.chunks = [None] * len(datasets)
        if dataset_prob is None:
            # If not provided, assign each dataset a probability proportional to its length.
            dataset_lens = [
                (math.floor(len(d) / bs) if drop_last else math.ceil(len(d) / bs))
                for d, bs in zip(datasets, batch_sizes)
            ]
            total_len = sum(dataset_lens)
            dataset_prob = torch.tensor([d_len / total_len for d_len in dataset_lens])
        else:
            assert len(dataset_prob) == len(datasets)
            dataset_prob = torch.tensor(dataset_prob)

        logging.info(f"Dataset mixing probabilities: {dataset_prob.tolist()}")
        assert dataset_prob.sum().item() == 1.0, "Probabilities should sum to 1.0"
        self.dataset_prob = dataset_prob

    def _set_dataset_epoch(self, dataset, epoch: int) -> None:
        if hasattr(dataset, "epoch"):
            dataset.epoch = epoch
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

    def get_loader(self, epoch) -> Iterable:
        dataloaders = []
        for d_idx, (dataset, batch_size) in enumerate(
            zip(self.datasets, self.batch_sizes)
        ):
            if self.phases_per_epoch > 1:
                # Major epoch that looops over entire dataset
                # len(main_epoch) == phases_per_epoch * len(epoch)
                main_epoch = epoch // self.phases_per_epoch

                # Phase with in the main epoch
                local_phase = epoch % self.phases_per_epoch

                # Start of new data-epoch or job is resumed after preemtion.
                if local_phase == 0 or self.chunks[d_idx] is None:
                    # set seed for dataset epoch
                    # If using RepeatFactorWrapper, this step currectly re-samples indices before chunking.
                    self._set_dataset_epoch(dataset, main_epoch)

                    # Separate random generator for subset sampling
                    g = torch.Generator()
                    g.manual_seed(main_epoch)
                    self.chunks[d_idx] = torch.chunk(
                        torch.randperm(len(dataset), generator=g),
                        self.phases_per_epoch,
                    )

                dataset = Subset(dataset, self.chunks[d_idx][local_phase])
            else:
                self._set_dataset_epoch(dataset, epoch)

            if torch.distributed.is_initialized():
                sampler = DistributedSampler(dataset, shuffle=self.shuffle)
                sampler.set_epoch(epoch)
            else:
                if self.shuffle:
                    sampler = RandomSampler(dataset)
                else:
                    sampler = SequentialSampler(dataset)

            batch_sampler = BatchSampler(sampler, batch_size, drop_last=self.drop_last)
            dataloaders.append(
                DataLoader(
                    dataset,
                    num_workers=self.num_workers,
                    pin_memory=self.pin_memory,
                    batch_sampler=batch_sampler,
                    collate_fn=self.collate_fn,
                    worker_init_fn=self.worker_init_fn,
                )
            )
        return MixedDataLoader(dataloaders, self.dataset_prob)

# 创建一个父类
class DatasetFolder():
    """
    Args:
        root (string): Root directory path.
        loader (callable): A function to load a sample given its path.
        extensions (tuple[string]): A list of allowed extensions.
            both extensions and is_valid_file should not be passed.
        transform (callable, optional): A function/transform that takes in
            a sample and returns a transformed version.
        target_transform (callable, optional): A function/transform that takes
            in the target and transforms it.
        is_valid_file (callable, optional): A function that takes path of a file
            and check if the file is a valid file (used to check of corrupt files)
            both extensions and is_valid_file should not be passed.
    """
    _repr_indent = 4
    def __init__(
            self,
            root: str,
            loader: Callable[[str], Any] = None,
            extensions: Optional[Tuple[str, ...]] = None,
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            is_valid_file: Optional[Callable[[str], bool]] = None,
            ) -> None:

        self.root = root
        self.loader = loader
        self.extensions = extensions
        self.transform = transform
        self.target_transform = target_transform
        self.is_valid_file = is_valid_file

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Args:
            index (int): Index

        Returns:
            tuple: (sample, target) where target is sample.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __repr__(self) -> str:
        head = "DatasetFolder " + self.__class__.__name__
        body = [f"Number of datapoints: {self.__len__()}"]
        if self.root is not None:
            body.append(f"Root location: {self.root}")
        body += self.extra_repr().splitlines()
        if hasattr(self, "transforms") and self.transform is not None:
            body += [repr(self.transforms)]
        lines = [head] + [" " * self._repr_indent + line for line in body]
        return "\n".join(lines)

    def extra_repr(self) -> str:
        return ""


class DiffsetsFolder(DatasetFolder):
    """
    A generic data loader where the samples are arranged in this way: ::

    root/xxx.npy

    Args:
        root (string): Root directory path.
        loader (callable): A function to load a sample given its path.
        transform (callable, optional): A function/transform that takes in
            a sample and returns a transformed version.
        target_transform (callable, optional): A function/transform that takes
            in the target and transforms it.
        is_valid_file (callable, optional): A function that takes path of a file
            and check if the file is a valid file (used to check of corrupt files)
            both extensions and is_valid_file should not be passed.
    """

    def __init__(
            self,
            root: str,
            loader: Callable[[str], Any] = None,
            extensions: Optional[Tuple[str, ...]] = ('.h5'),
            data_preprocessor:Optional[Callable] = None,
            transform: Optional[Callable] = None,
            target_transform: Optional[Callable] = None,
            augment_horizontal_flip=False,
            args: Optional[Any] = None,
            ) -> None:
        super(DiffsetsFolder, self).__init__(root, loader, transform=transform,
                                            target_transform=target_transform)
        self.args = args
        self.num_frames = args.num_frames_every_batch
        self.use_spatial_parallel = args.use_spatial_parallel if hasattr(args, 'use_spatial_parallel') else False

        self.data_frames = [n for n in os.listdir(root) if n.endswith(extensions)]
        self.frame_pointers = {v:0 for v in self.data_frames}
        self.every_data_frames_num = {}
        self.every_data_frames_xnum = {}
        self.every_data_cycle_num = {}
        self.every_data_start = {}
        self.every_data_positions = {}
        self.every_data_flags = {}
        self.read_frames = {v: set() for v in self.data_frames}

        for name in self.data_frames:
            pth = os.path.join(root, name)
            with h5py.File(pth, 'r') as f:
                self.every_data_frames_num[name] = len(f['data'])
                self.every_data_positions[name] = f['positions/positions'][:]
                
                if self.use_spatial_parallel:
                    # 空间并行模式下的额外初始化
                    self.every_data_frames_xnum[name] = math.floor(np.sqrt(len(f['positions/positions'][:])))
                    self.every_data_cycle_num[name] = (self.every_data_frames_xnum[name]//math.floor(np.sqrt(self.num_frames)))
                    starts = []
                    for i in range(self.every_data_cycle_num[name]):
                        for j in range(self.every_data_cycle_num[name]):
                            start = 2 * self.every_data_frames_xnum[name] * i + 2 * j
                            starts.append(start)
                    self.every_data_start[name] = starts
                    self.every_data_flags[name] = [0] * len(f['data'])

        self.transform = transform
        self.data_preprocessor = data_preprocessor

    def __len__(self) -> int:
        return sum(self.every_data_frames_num.values()) // self.num_frames

    def __getitem__(self, index) -> Dict[str, Any]:
        """
        Args:
            index (int): Index

        Returns:
            input: Dict[diffraction's, positions]
        """
        experi = random.choice(self.data_frames)
        current_frame = self.frame_pointers[experi]

        # 读取数据文件
        with h5py.File(os.path.join(self.root, experi), 'r') as f:
            # 获取连续的num_frames帧数据
            data = []
            frame_idx = []

            if self.data_preprocessor is not None and self.use_spatial_parallel:
                new_idx = self.data_preprocessor.get_indices_kmeans_pretrain(current_frame,self.num_frames,self.every_data_positions[experi],flags=self.every_data_flags[experi])
                new_idx = sorted(new_idx)
                for i in range(self.num_frames):
                    if new_idx[i] >= self.every_data_frames_num[experi]:
                        current_frame = 0
                        new_idx = self.data_preprocessor.get_indices_kmeans_pretrain(current_frame,self.num_frames,self.every_data_positions[experi],flags=self.every_data_flags[experi])
                    data.append(f['data'][f'frame{new_idx[i]}'])
                    frame_idx.append(new_idx[i])
                probe_label = f['data'].attrs['probe_type']
                positions = f['positions']['positions'][new_idx]
                for idx in frame_idx:
                    self.every_data_flags[experi][idx] = 1
            else:
                for i in range(self.num_frames):
                    if current_frame + i >= self.every_data_frames_num[experi]:
                        current_frame = 0
                    data.append(f['data'][f'frame{current_frame + i}'])
                    frame_idx.append(current_frame + i)
                probe_label = f['data'].attrs['probe_type']
                positions = f['positions']['positions'][current_frame:current_frame + self.num_frames]


            # 更新当前帧指针, 如果达到数据帧的末尾, 则随机选择一个起始帧
            if self.data_preprocessor is not None and self.use_spatial_parallel:
                if np.sum(self.every_data_flags[experi])>= self.every_data_frames_num[experi]-self.num_frames:
                    self.every_data_flags[experi] = [0]*self.every_data_frames_num[experi]
                    self.frame_pointers[experi] = random.randint(0, self.every_data_frames_num[experi]-1)
                else:
                    for i in range(self.every_data_frames_num[experi]):
                        if self.every_data_flags[experi][i] == 0:
                            self.frame_pointers[experi] = (i) % self.every_data_frames_num[experi]
                            break
            else:
                self.frame_pointers[experi] = (current_frame + self.num_frames) % self.every_data_frames_num[experi]
                if self.frame_pointers[experi] == 0:
                    self.frame_pointers[experi] = random.randint(0, self.every_data_frames_num[experi] - self.num_frames)
            
            # 转换为numpy数组
            data = np.array(data)[:, np.newaxis, ...]
            target = data
            positions = np.array(positions)
            frame_idx = np.array(frame_idx)
            resolution = np.array(f['resolution']['obj_psize'])
            energy = np.array(f['meta']['energy'])
            distance = np.array(f['meta']['distance'])
            psize = np.array(f['meta']['psize'])

            # 预处理
            if self.data_preprocessor is not None:
                data = self.data_preprocessor.sqrt_op(data)
                data = self.data_preprocessor.normalize_op(data)
                target = self.data_preprocessor.sqrt_op(target)
                
            # 数据增强
            if self.transform is not None:
                data = self.transform(data)

            # target处理
            target = torch.from_numpy(target)
                
            # 返回数据、位置信息和实验名称
            return {'diffraction': data, 
                    'target': target, 
                    'probe_label': probe_label, 
                    'positions': positions, 
                    'frame_idx': frame_idx,
                    'resolution': resolution,
                    'energy': energy,
                    'distance': distance,
                    'psize': psize}

class PatchDataset(Dataset):
    """
    改进的Ptychography Patch数据集
    
    整合了DataPreprocessor和DiffsetsFolder的功能，支持：
    - 单patch训练模式（当前项目）
    - 连续扫描位置读取（参考您的代码）
    - 复数两通道表示
    - K-means位置选择
    - 数据预处理和增强
    - 多文件混合加载
    """
    
    def __init__(self, 
                 data_config: Dict,
                 split: str = "train",
                 transform: Optional[callable] = None,
                 num_frames: int = 1,
                 use_sequential: bool = False,
                 max_files: int = 5):
        """
        Args:
            data_config: 数据配置字典
            split: 数据集分割 ("train", "val", "test")
            transform: 数据变换函数
            num_frames: 每个样本的帧数（1为单patch模式）
            use_sequential: 是否使用连续扫描位置
            max_files: 最大文件数量限制
        """
        self.root = data_config['root']
        self.probe_root = data_config.get('probe_root', './data/probe')
        self.split = split
        self.transform = transform
        self.num_frames = num_frames
        self.use_sequential = use_sequential
        self.max_files = max_files
        self.fft_pad = data_config.get('fft_pad', 0)
        self.scale_mode = data_config.get('scale_mode', 'per_dataset')
        self.clean_data = data_config.get('clean_data', False)  # 是否清洗数据中的NaN/Inf
        
        # 从配置文件读取模式设置
        self.use_spatial_parallel = data_config.get('use_spatial_parallel', True)
        self.use_data_preprocessor = True  # 总是使用DataPreprocessor
        
        # 初始化数据预处理器（总是使用）
        data_path = os.path.join(self.root, self.split) if self.split else self.root
        self.data_preprocessor = DataPreprocessor(
            root_path=data_path,
            extensions=('.h5',),
            max_files=max_files,
            num_frames_every_batch=num_frames,
            use_spatial_parallel=self.use_spatial_parallel
        )
        self.h5_files = self.data_preprocessor.data_files
        
        # 加载探针数据
        self.probes = self._load_probes()
        
        # 扫描数据索引 - 参考DiffvalsetsFolder的逻辑
        # use_data_preprocessor总是为True，根据use_spatial_parallel决定是否使用K-means
        if self.use_spatial_parallel:
            self.items = self._scan_data_index_kmeans()
        else:
            self.items = self._scan_data_index_sequential()
        
        # 计算缩放因子
        if self.scale_mode == 'per_dataset':
            self.scale_factor = 1.0
        else:
            self.scale_factor = 1.0
        
        print(f"=== PatchDataset Init ===")
        print(f"Root: {self.root}, Split: {split}")
        print(f"Loaded {len(self.items)} samples")
        print(f"Found {len(self.h5_files)} h5 files, frames per sample: {num_frames}")
        print(f"Using DataPreprocessor with spatial_parallel={self.use_spatial_parallel}")
        print(f"=========================")
    
    def _get_h5_files(self) -> List[str]:
        """获取h5文件列表"""
        if self.split:
            split_dir = os.path.join(self.root, self.split)
        else:
            split_dir = self.root
            
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Data directory not found: {split_dir}")
        
        h5_files = [f for f in os.listdir(split_dir) if f.endswith(('.h5', '.hdf5'))]
        if len(h5_files) == 0:
            raise ValueError(f"No h5 files found in {split_dir}")
        
        return h5_files
    
    def _load_probes(self) -> Dict[str, List[np.ndarray]]:
        """加载探针数据"""
        probes = {
            'FCC': [],
            'KB': [],
            'dls': []
        }
        
        if not os.path.exists(self.probe_root):
            print(f"Warning: Probe directory {self.probe_root} not found. Using default probes.")
            return probes
            
        probes_list = os.listdir(self.probe_root)
        for probe_name in probes_list:
            if probe_name.endswith(('.npy', '.npz')):
                probe = np.load(os.path.join(self.probe_root, probe_name))
                if 'FCC' in probe_name:
                    probes['FCC'].append(probe)
                elif 'KB' in probe_name:
                    probes['KB'].append(probe)
                elif 'dls' in probe_name:
                    probes['dls'].append(probe)
        
        return probes
    
    def _scan_data_index_kmeans(self) -> List[Dict]:
        """使用K-means方式扫描数据索引（参考您的代码逻辑）"""
        items = []
        
        if not self.use_data_preprocessor:
            raise ValueError("K-means selection requires data_preprocessor")
        
        # 使用DataPreprocessor的总batch数
        total_batches = self.data_preprocessor.total_batches
        
        for batch_idx in range(total_batches):
            # 获取文件和帧信息
            file_name, frame_start, _ = self.data_preprocessor.get_frame_info_kmeans(batch_idx)
            
            items.append({
                'file_name': file_name,
                'start_idx': frame_start,
                'num_frames': self.num_frames,
                'batch_idx': batch_idx,
                'use_kmeans': True
            })
        
        return items
    
    def _scan_data_index_sequential(self) -> List[Dict]:
        """顺序模式数据索引扫描（参考DiffvalsetsFolder逻辑）"""
        items = []
        
        # 使用DataPreprocessor的总帧数进行顺序扫描
        total_frames = self.data_preprocessor.total_frames
        
        for frame_idx in range(total_frames):
            # 获取文件和帧信息
            file_name, frame_start, _ = self.data_preprocessor.get_frame_info(frame_idx)
            
            items.append({
                'file_name': file_name,
                'start_idx': frame_start,
                'num_frames': self.num_frames,
                'global_idx': frame_idx,
                'use_kmeans': False
            })
        
        return items
    
    def _initialize_file_info(self):
        """初始化h5文件信息，类似您代码中的逻辑"""
        for file_name in self.h5_files:
            if self.split:
                file_path = os.path.join(self.root, self.split, file_name)
            else:
                file_path = os.path.join(self.root, file_name)
            
            with h5py.File(file_path, 'r') as f:
                # 获取数据帧数量（参考您的代码格式）
                if 'data' in f:
                    num_frames = len(f['data'])
                    probe_attr = f['data'].attrs.get('probe_type', 'default')
                else:
                    data_keys = [k for k in f.keys() if k.startswith('frame')]
                    num_frames = len(data_keys)
                    probe_attr = 'default'
                
                # 获取位置信息
                if 'positions/positions' in f:
                    positions = f['positions/positions'][:]
                elif 'positions' in f:
                    positions = f['positions'][:]
                else:
                    raise ValueError('positions not found in h5 file')
                
                self.file_info[file_name] = {
                    'num_frames': num_frames,
                    'positions': positions,
                    'probe_type': probe_attr
                }
    def _scan_data_index(self) -> List[Dict]:
        """扫描数据索引，支持单patch和连续帧模式"""
        items = []
        
        for file_name in self.h5_files:
            file_info = self.file_info[file_name]
            num_frames = file_info['num_frames']
            
            if self.num_frames == 1:
                # 单patch模式：每个位置作为一个样本
                for pos_idx in range(num_frames):
                    items.append({
                        'file_name': file_name,
                        'start_idx': pos_idx,
                        'num_frames': 1,
                        'positions': [file_info['positions'][pos_idx]],
                        'probe_type': file_info['probe_type']
                    })
            else:
                # 连续帧模式：按num_frames分组
                for start_idx in range(0, num_frames - self.num_frames + 1, self.num_frames):
                    end_idx = min(start_idx + self.num_frames, num_frames)
                    items.append({
                        'file_name': file_name,
                        'start_idx': start_idx,
                        'num_frames': end_idx - start_idx,
                        'positions': file_info['positions'][start_idx:end_idx],
                        'probe_type': file_info['probe_type']
                    })
        return items
        
    def _load_sample(self, item: Dict) -> Dict[str, torch.Tensor]:
        """加载样本，参考DiffvalsetsFolder.__getitem__的逻辑"""
        file_name = item['file_name']
        start_idx = item['start_idx']
        num_frames = item['num_frames']
        use_kmeans = item.get('use_kmeans', False)
        global_idx = item.get('global_idx', start_idx)
        
        # 使用DataPreprocessor处理数据（参考DiffvalsetsFolder逻辑）
        if self.use_spatial_parallel:
            # 空间并行模式：使用K-means选择
            probe_label, positions, data_array, target_array, frame_idx_list, valid_frames = \
                self.data_preprocessor.process_single_data_kmeans(file_name, start_idx, num_frames)
        else:
            # 顺序模式：使用顺序选择
            probe_label, positions, data_array, target_array, frame_idx_list, valid_frames = \
                self.data_preprocessor.process_single_data(file_name, start_idx, num_frames)
        
        # 应用数据预处理（参考您的代码）
        data_array = np.sqrt(data_array)  # sqrt操作
        data_array = self.data_preprocessor.normalize_op(data_array)  # normalize操作
        
        # 【数据清洗】如果启用，清除NaN/Inf
        # 使用最简单可靠的方法：让 numpy 自动根据 dtype 处理
        if self.clean_data:
            # np.nan_to_num 会自动根据数组类型选择合适的替换值
            # 对于复数：NaN -> 0+0j, 对于实数：NaN -> 0.0
            data_array = np.nan_to_num(data_array, copy=False)
            target_array = np.nan_to_num(target_array, copy=False)
        
        # 转换为torch tensor
        I_patches = torch.from_numpy(data_array).float()  # (num_frames, 1, H, W)
        
        # 处理target数组（复数数据）
        O_patches = []
        for i in range(len(target_array)):
            # 获取单个target，确保维度正确
            target_i = target_array[i]
            
            # 如果有多余的维度，移除它
            while target_i.ndim > 2 and target_i.shape[0] == 1:
                target_i = target_i.squeeze(0)
            
            if np.iscomplexobj(target_i):
                # 复数target，转换为两通道
                O_patch = np.stack([target_i.real, target_i.imag], axis=0)  # (2, H, W)
            else:
                # 实数target，假设为振幅，相位设为0
                O_patch = np.stack([target_i, np.zeros_like(target_i)], axis=0)  # (2, H, W)
            
            O_patches.append(O_patch)
        
        O_patches = torch.from_numpy(np.array(O_patches)).float()  # (num_frames, 2, H, W)
        
        # 获取探针数据
        P_patch = self._get_probe_for_type(probe_label, I_patches.shape[-2:])
        

        
        # 处理维度并生成O_init（使用反投影）
        # 确保所有tensor的维度都正确
        
        # 确保I_patches和O_patches维度正确
        if self.num_frames == 1:
            # 单帧模式：移除num_frames维度
            if I_patches.dim() == 4 and I_patches.shape[0] == 1:  # (1, 1, H, W)
                I_single = I_patches  # 保持 (1, 1, H, W) 用于local_backproj_sqrtI
                I_patches = I_patches.squeeze(0)  # (1, H, W) 用于最终输出
            else:
                I_single = I_patches.unsqueeze(0)  # 确保是 (1, 1, H, W)
                
            if O_patches.dim() == 4 and O_patches.shape[0] == 1:  # (1, 2, H, W)
                O_patches = O_patches.squeeze(0)  # (2, H, W) 
                
            # 生成O_init
            P_input = P_patch.unsqueeze(0)  # (1, 2, H, W)
            O_init_batch = local_backproj_sqrtI(I_single, P_input)  # (1, 2, H, W)
            O_init = O_init_batch.squeeze(0)  # (2, H, W)
        else:
            # 多帧模式：保持num_frames维度
            O_inits = []
            for t in range(self.num_frames):
                # 确保每一帧的维度正确
                if I_patches.dim() == 4:  # (num_frames, 1, H, W)
                    I_t = I_patches[t:t+1]  # (1, 1, H, W)
                else:  # (num_frames, H, W)
                    I_t = I_patches[t:t+1].unsqueeze(1)  # (1, 1, H, W)
                
                P_input = P_patch.unsqueeze(0)  # (1, 2, H, W)
                O_init_t = local_backproj_sqrtI(I_t, P_input).squeeze(0)  # (2, H, W)
                O_inits.append(O_init_t)
            O_init = torch.stack(O_inits, dim=0)  # (num_frames, 2, H, W)
        
        # 确保所有返回的张量都有正确的维度用于DataLoader batch组合
        # DataLoader期望所有张量维度一致，以便正确堆叠
        
        # 确保返回的张量都有正确的维度结构
        # 统一处理：无论单帧还是多帧，都返回兼容的形状
        
        # 验证并修正维度
        
        if self.num_frames == 1:
            # 单帧模式：确保没有额外的batch维度
            # 期望最终形状：(2, H, W), (1, H, W), (2, H, W), (2, H, W)
            if O_patches.dim() == 4 and O_patches.shape[0] == 1:  # (1, 2, H, W) -> (2, H, W)
                final_O_patch = O_patches.squeeze(0)
            elif O_patches.dim() == 3:  # (2, H, W)
                final_O_patch = O_patches
            else:
                raise ValueError(f"Unexpected O_patches shape: {O_patches.shape}")
                
            if I_patches.dim() == 4 and I_patches.shape[0] == 1:  # (1, 1, H, W) -> (1, H, W)
                final_I_patch = I_patches.squeeze(0)
            elif I_patches.dim() == 3:  # (1, H, W)
                final_I_patch = I_patches
            else:
                raise ValueError(f"Unexpected I_patches shape: {I_patches.shape}")
                
            if O_init.dim() == 3:  # (2, H, W)
                final_O_init = O_init
            else:
                raise ValueError(f"Unexpected O_init shape: {O_init.shape}")
                
            final_P_patch = P_patch  # 应该已经是 (2, H, W)
        else:
            # 多帧模式
            final_O_patch = O_patches  # (num_frames, 2, H, W)
            final_I_patch = I_patches  # (num_frames, 1, H, W)  
            final_P_patch = P_patch    # (2, H, W)
            final_O_init = O_init      # (num_frames, 2, H, W)
        
        # Debug: 确保张量连续性，有时非连续张量会导致DataLoader问题
        final_O_patch = final_O_patch.contiguous()
        final_I_patch = final_I_patch.contiguous()
        final_P_patch = final_P_patch.contiguous()
        final_O_init = final_O_init.contiguous()
        

        
        return {
            'O_patch': final_O_patch,
            'I_patch': final_I_patch,
            'P_patch': final_P_patch,
            'O_init_patch': final_O_init,
            'positions': torch.tensor(positions).float(),
            'frame_indices': torch.tensor(frame_idx_list),
            'scale_factor': self.scale_factor,
            'num_frames': num_frames
        }
    
    def _get_probe_for_type(self, probe_type: str, patch_shape: Tuple[int, int]) -> torch.Tensor:
        """根据探针类型获取探针数据"""
        H, W = patch_shape
        
        if probe_type and len(self.probes.get(probe_type.upper(), [])) > 0:
            # 使用加载的探针
            probe_list = self.probes[probe_type.upper()]
            probe = random.choice(probe_list)  # 随机选择一个探针
            
            if np.iscomplexobj(probe):
                P_patch = np.stack([probe.real, probe.imag], axis=0)
            else:
                # 如果是实数探针，假设为振幅，相位设为0
                P_patch = np.stack([probe, np.zeros_like(probe)], axis=0)
        else:
            # 生成默认探针
            P_complex = self._generate_default_probe(H, W)
            P_patch = np.stack([P_complex.real, P_complex.imag], axis=0)
        
        return torch.from_numpy(P_patch).float()
    
    def _generate_default_probe(self, H: int, W: int) -> np.ndarray:
        """生成默认高斯探针"""
        y, x = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
        r = np.sqrt(x**2 + y**2)
        amplitude = np.exp(-r**2 / (2 * 0.3**2))
        return amplitude * np.exp(1j * np.zeros_like(amplitude))
    
    def __len__(self) -> int:
        return len(self.items)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取数据样本，兼容单patch和多帧模式"""
        item = self.items[idx]
        sample = self._load_sample(item)
        
        if self.transform is not None:
            sample = self.transform(sample)
        
        # 为单patch模式返回兼容格式
        if self.num_frames == 1:
            return {
                'O_patch': sample['O_patch'],
                'I_patch': sample['I_patch'], 
                'P_patch': sample['P_patch'],
                'O_init_patch': sample['O_init_patch'],
                'position': sample['positions'][0] if len(sample['positions']) > 0 else torch.zeros(2),
                'scale_factor': sample['scale_factor']
            }
        else:
            return sample

class GlobalCropDataset(Dataset):
    """
    全局裁剪数据集,使用随机裁剪对样品进行裁剪
    """
    def __init__(self,
                 data_config: Dict,
                 split: str = "train",
                 transform: Optional[callable] = None,
                 num_frames: int = 1,
                 max_files: int = 5):
        """
        Args:
            root_path: 数据根路径
            split: 数据集分割
            transform: 数据变换函数
            num_frames: 每个样本的帧数
            use_sequential: 是否使用连续扫描位置
            max_files: 最大文件数量限制
        """
        self.root_path = data_config['root']
        self.split = split
        self.transform = transform
        self.num_frames = num_frames
        self.max_files = max_files
        self.fft_pad = data_config.get('fft_pad', 0)
        self.scale_mode = data_config.get('scale_mode', 'per_dataset')
        self.use_spatial_parallel = data_config.get('use_spatial_parallel', True)
        self.clean_data = data_config.get('clean_data', False)  # 是否清洗数据中的NaN/Inf
        self.h5_files = [n for n in os.listdir(self.root_path) if n.endswith(('.h5', '.hdf5'))]
        self.items = self._get_h5_files()
        self.scale_factor = 1.0
        print(f"=== GlobalCropDataset Init ===")
        print(f"Root: {self.root_path}, Split: {split}")
        print(f"Loaded {len(self.h5_files)} h5 files")
        print(f"=========================")
    
    def _get_h5_files(self) -> List[str]:
        items = []
        for h5_file in self.h5_files:
            items.append({
                'file_name': h5_file
            })
        return items
    
    def _next_power_of_2(self, n: int) -> int:
        """计算最接近的2的幂次"""
        if n <= 0:
            return 1
        return 1 << (n - 1).bit_length()

    def _pad_to_power_of_2(self, array: np.ndarray) -> np.ndarray:
        """将数组补零到最接近的2的幂次尺寸"""
        if len(array.shape) < 2:
            return array

        H, W = array.shape[-2:]
        target_H = self._next_power_of_2(H)
        target_W = self._next_power_of_2(W)

        # 计算需要补零的量
        pad_H = target_H - H
        pad_W = target_W - W

        if pad_H > 0 or pad_W > 0:
            pad_top = pad_H // 2
            pad_bottom = pad_H - pad_top
            pad_left = pad_W // 2
            pad_right = pad_W - pad_left

            # 构建补零参数
            pad_width = []
            for i in range(len(array.shape)):
                if i == len(array.shape) - 2:  # H维度
                    pad_width.append((pad_top, pad_bottom))
                elif i == len(array.shape) - 1:  # W维度
                    pad_width.append((pad_left, pad_right))
                else:
                    pad_width.append((0, 0))

            array = np.pad(array, pad_width, mode='constant', constant_values=0)

        return array

    def _pad_to_target_size(self, array: np.ndarray, target_H: int, target_W: int) -> np.ndarray:
        """将数组补零到指定的目标尺寸"""
        if len(array.shape) < 2:
            return array

        h, w = array.shape[-2:]

        if target_H > h or target_W > w:
            # 计算需要四周补零的量
            pad_height = max(target_H - h, 0)
            pad_width = max(target_W - w, 0)
            # 上下左右均匀补零
            pad_top = pad_height // 2
            pad_bottom = pad_height - pad_top
            pad_left = pad_width // 2
            pad_right = pad_width - pad_left

            # 构建补零参数
            pad_width_params = []
            for i in range(len(array.shape)):
                if i == len(array.shape) - 2:  # H维度
                    pad_width_params.append((pad_top, pad_bottom))
                elif i == len(array.shape) - 1:  # W维度
                    pad_width_params.append((pad_left, pad_right))
                else:
                    pad_width_params.append((0, 0))

            array = np.pad(array, pad_width_params, mode='constant', constant_values=0)

        return array

    def _load_sample(self, item: Dict) -> Dict[str, torch.Tensor]:
        """加载样本"""
        file_name = item['file_name']
        file_path = os.path.join(self.root_path, file_name)
        with h5py.File(file_path, 'r') as f:
            data = np.array(f['Object_fov']['Object_fov'])
            o_init = np.array(f['Object_init']['Object_init'])
            positions = np.array(f['positions']['positions'])
            probe_type = f['data'].attrs['probe_type']

            # H_old, W_old = data.shape[-2:]
            # # 1. 将o_init补零到其尺寸最接近的2的幂次尺寸
            # o_init = self._pad_to_power_of_2(o_init)

            # # 2. 将data的尺寸补零到和经过处理后的o_init的尺寸
            # final_H, final_W = o_init.shape[-2:]
            # data = self._pad_to_target_size(data, final_H, final_W)
            # H, W = data.shape[-2:]

            # delta_H = (H_old - H) // 2
            # delta_W = (W_old - W) // 2
            # positions = positions + np.array([delta_H, delta_W])

            if data.shape[-1] < 512 or data.shape[-2] < 512:
                data = self._pad_to_target_size(data, 512, 512)
            if o_init.shape[-1] < 512 or o_init.shape[-2] < 512:
                o_init = self._pad_to_target_size(o_init, 512, 512)
            
            # 【数据清洗】如果启用，清除NaN/Inf
            # 使用最简单可靠的方法：不指定替换值，让 numpy 自动处理
            if self.clean_data:
                # 简单版本：np.nan_to_num 会自动根据 dtype 选择合适的替换值
                # NaN -> 0, +Inf -> 最大有限值, -Inf -> 最小有限值
                data = np.nan_to_num(data, copy=False)
                o_init = np.nan_to_num(o_init, copy=False)
            
            return {
                'O_patch': self._to_two_channel_tensor(data),
                'O_init_patch': self._to_two_channel_tensor(o_init),
                'positions': positions,
                'probe_type': probe_type
            }
    
    def _to_two_channel_tensor(self, arr):
        if isinstance(arr, torch.Tensor):
            return arr
        if np.iscomplexobj(arr):
            arr = np.stack([arr.real, arr.imag], axis=0)
        elif arr.ndim == 2:
            arr = np.stack([arr, np.zeros_like(arr)], axis=0)
        return torch.from_numpy(arr).float()
    
    def __len__(self) -> int:
        return len(self.h5_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        sample = self._load_sample(item)

        # 统一在sample字典级别应用数据增强（随机裁剪等）
        if self.transform is not None:
            sample = self.transform(sample)

        return {
            'O_patch': sample['O_patch'],
            'O_init_patch': sample['O_init_patch'],
            # 'positions': sample['positions'],
            'probe_type': sample['probe_type']
        }


class SimulatedPatchDataset(Dataset):
    """
    仿真patch数据集生成器
    
    用于快速生成训练数据，无需预先保存文件
    """
    
    def __init__(self,
                 num_samples: int,
                 patch_size: int = 256,
                 probe_size: int = 200,
                 noise_level: float = 0.1,
                 device: str = 'cpu'):
        """
        Args:
            num_samples: 样本数量
            patch_size: patch尺寸
            probe_size: 探针尺寸
            noise_level: 噪声水平
            device: 生成设备
        """
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.probe_size = probe_size
        self.noise_level = noise_level
        self.device = device
        
        # 生成固定的探针
        self.probe = self._generate_probe()
    
    def _generate_probe(self) -> torch.Tensor:
        """生成探针复场"""
        # 简单的高斯探针
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, self.probe_size),
            torch.linspace(-1, 1, self.probe_size),
            indexing='ij'
        )
        
        # 幅度：高斯分布
        sigma = 0.3
        amp = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        # 相位：随机相位或简单的二次相位
        phase = 0.5 * (x**2 + y**2)
        
        # 组合复场
        probe_complex = amp * torch.exp(1j * phase)
        
        # 扩展到patch尺寸（中心放置）
        probe_patch = torch.zeros(self.patch_size, self.patch_size, dtype=torch.complex64)
        start = (self.patch_size - self.probe_size) // 2
        end = start + self.probe_size
        probe_patch[start:end, start:end] = probe_complex
        
        # 转换为两通道
        return torch.stack([probe_patch.real, probe_patch.imag], dim=0)
    
    def _generate_sample_object(self) -> torch.Tensor:
        """生成随机样品复场"""
        # 随机振幅（平滑的）
        amp = torch.rand(self.patch_size, self.patch_size) * 0.5 + 0.5
        
        # 应用高斯平滑
        import torch.nn.functional as F
        kernel_size = 5
        sigma = 2.0
        kernel = torch.exp(-0.5 * ((torch.arange(kernel_size) - kernel_size//2) / sigma)**2)
        kernel = kernel / kernel.sum()
        kernel_2d = kernel.unsqueeze(0) * kernel.unsqueeze(1)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        
        amp = F.conv2d(amp.unsqueeze(0).unsqueeze(0), kernel_2d, padding=kernel_size//2)
        amp = amp.squeeze()
        
        # 随机相位
        phase = (torch.rand(self.patch_size, self.patch_size) - 0.5) * 2 * np.pi
        
        # 应用平滑
        phase = F.conv2d(phase.unsqueeze(0).unsqueeze(0), kernel_2d, padding=kernel_size//2)
        phase = phase.squeeze()
        
        # 组合复场
        obj_complex = amp * torch.exp(1j * phase)
        
        return torch.stack([obj_complex.real, obj_complex.imag], dim=0)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """生成单个样本"""
        # 生成随机样品
        O_patch = self._generate_sample_object()
        P_patch = self.probe
        
        # 正演计算强度
        from .forward import forward_intensity_patch
        I_patch = forward_intensity_patch(
            O_patch.unsqueeze(0), 
            P_patch.unsqueeze(0)
        ).squeeze(0)  # (1, H, W)
        
        # 添加泊松噪声
        if self.noise_level > 0:
            # 缩放到合理的光子计数范围
            photon_scale = 1000.0
            I_noisy = torch.poisson(I_patch * photon_scale) / photon_scale
            I_patch = I_noisy
        
        # 生成O_init
        O_init = local_backproj_sqrtI(I_patch.unsqueeze(0), P_patch.unsqueeze(0))[0]
        
        return {
            'O_patch': O_patch,
            'I_patch': I_patch,
            'P_patch': P_patch,
            'O_init_patch': O_init,
            'position': torch.tensor([0.0, 0.0]),
            'scale_factor': 1.0
        }


def create_patch_dataloader(data_config: Dict, 
                           split: str = "train",
                           batch_size: int = 8,
                           num_workers: int = 4,
                           shuffle: bool = True,
                           pin_memory: bool = False,
                           num_frames: int = 1,
                           use_sequential: bool = False,
                           use_mixed_dataset: bool = False,
                           dataset_prob: Optional[List[float]] = None) -> Union[DataLoader, MixedDataLoader]:
    """
    创建patch数据加载器，支持h5文件、连续扫描位置和混合数据集
    
    Args:
        data_config: 数据配置
        split: 数据集分割
        batch_size: 批大小
        num_workers: 工作进程数
        shuffle: 是否打乱
        pin_memory: 是否锁定内存
        num_frames: 每个样本的帧数（1为单patch模式）
        use_sequential: 是否使用连续扫描位置
        use_mixed_dataset: 是否使用混合数据集模式
        dataset_prob: 混合数据集的概率分布
        
    Returns:
        DataLoader或MixedDataLoader实例
    """
    if data_config.get('type') == 'simulated':
        dataset = SimulatedPatchDataset(
            num_samples=data_config.get('num_samples', 1000),
            patch_size=data_config.get('patch_size', 256),
            probe_size=data_config.get('probe_size', 200),
            noise_level=data_config.get('noise_level', 0.1)
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == 'train')
        )
    
    elif use_mixed_dataset:
        # 使用混合数据集模式（参考build_pretrain_dataset逻辑）
        try:
            datasets = build_patch_datasets(data_config, split, num_frames, use_sequential)
            
            if len(datasets) == 1:
                # 只有一个数据集，直接返回普通DataLoader
                return DataLoader(
                    datasets[0],
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    drop_last=(split == 'train')
                )
            else:
                # 多个数据集，使用TorchTrainMixedDataset
                batch_sizes = [batch_size] * len(datasets)
                mixed_dataset = TorchTrainMixedDataset(
                    datasets=datasets,
                    batch_sizes=batch_sizes,
                    num_workers=num_workers,
                    shuffle=shuffle,
                    pin_memory=pin_memory,
                    drop_last=(split == 'train'),
                    dataset_prob=dataset_prob
                )
                return mixed_dataset
        except Exception as e:
            print(f"混合数据集创建失败: {e}")
            print("尝试使用单一数据集模式...")
            # 降级到单一数据集模式 - 尝试找到第一个有效的探针目录
            try:
                root_path = data_config['root']
                subdirs = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
                
                for subdir in subdirs[:1]:  # 只使用第一个探针目录
                    probe_dir_path = os.path.join(root_path, subdir)
                    target_path = None
                    
                    if split == 'train':
                        train_path = os.path.join(probe_dir_path, 'train')
                        if os.path.exists(train_path):
                            target_path = train_path
                    elif split in ['test', 'val']:
                        test_path = os.path.join(probe_dir_path, 'test')
                        if os.path.exists(test_path):
                            target_path = test_path
                    
                    if target_path and os.path.exists(target_path):
                        # 创建新的配置，指向找到的目录
                        fallback_config = data_config.copy()
                        fallback_config['root'] = target_path
                        
                        dataset = PatchDataset(
                            fallback_config, 
                            split="",  # 空split，因为已经在具体目录中
                            num_frames=num_frames,
                            use_sequential=use_sequential,
                            max_files=data_config.get('max_files', 5)
                        )
                        
                        print(f"成功使用单一数据集模式: {subdir}/{split}")
                        return DataLoader(
                            dataset,
                            batch_size=batch_size,
                            shuffle=shuffle,
                            num_workers=num_workers,
                            pin_memory=pin_memory,
                            drop_last=(split == 'train')
                        )
                
                raise ValueError(f"无法找到有效的 {split} 数据目录")
                
            except Exception as fallback_error:
                print(f"单一数据集模式也失败: {fallback_error}")
                raise ValueError(f"所有数据加载方式都失败了: 混合模式 - {e}, 单一模式 - {fallback_error}")
    
    else:
        # 单一数据集模式
        dataset = PatchDataset(
            data_config, 
            split=split, 
            num_frames=num_frames,
            use_sequential=use_sequential,
            max_files=data_config.get('max_files', 5)
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == 'train')
        )

def create_global_dataloader(data_config: Dict, 
                             split: str = "train",
                             batch_size: int = 8,
                             num_workers: int = 4,
                             transform: Optional[Callable] = None,
                             shuffle: bool = True,
                             pin_memory: bool = False) -> DataLoader:
    """
    创建全局数据加载器
    """
    if data_config.get('type') == 'simulated':
        dataset = SimulatedPatchDataset(
            num_samples=data_config.get('num_samples', 1000),
            patch_size=data_config.get('patch_size', 256),
            probe_size=data_config.get('probe_size', 200),
            noise_level=data_config.get('noise_level', 0.1)
        )
        
        # 注意：DataLoader不支持transform参数，应在Dataset内部处理transform
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == 'train')
        )
    
    elif data_config.get('use_mixed_dataset'):
        # 使用混合数据集模式（参考build_pretrain_dataset逻辑）
        try:
            datasets = build_global_datasets(data_config, split, transform)
            
            if len(datasets) == 1:
                # 只有一个数据集，直接返回普通DataLoader
                return DataLoader(
                    datasets[0],
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    drop_last=(split == 'train')
                )
            else:
                # 多个数据集，使用TorchTrainMixedDataset
                batch_sizes = [batch_size] * len(datasets)
                mixed_dataset = TorchTrainMixedDataset(
                    datasets=datasets,
                    batch_sizes=batch_sizes,
                    num_workers=num_workers,
                    shuffle=shuffle,
                    pin_memory=pin_memory,
                    drop_last=(split == 'train'),
                    dataset_prob=data_config.get('dataset_prob', None)
                )
                return mixed_dataset
        except Exception as e:
            print(f"全局数据集创建失败: {e}")
            raise ValueError(f"所有数据加载方式都失败了: 混合模式 - {e}")


def build_patch_datasets(data_config: Dict, split: str, num_frames: int, use_sequential: bool) -> List[PatchDataset]:
    """
    构建多个patch数据集
    
    Args:
        data_config: 数据配置
        split: 数据集分割（train/test/val）
        num_frames: 每个样本的帧数
        use_sequential: 是否使用连续扫描位置
        
    Returns:
        数据集列表
    """
    datasets = []
    root_path = data_config['root']  # 直接使用根路径
    
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"Data directory not found: {root_path}")
    
    # 扫描所有探针类型目录（如FCC_probe, KB_probe等）
    subdirs = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    
    if len(subdirs) == 0:
        raise ValueError(f"No probe directories found in {root_path}")
    
    print(f"发现 {len(subdirs)} 个探针目录，创建混合数据集...")
    
    for subdir in subdirs[:data_config.get('max_dirs', 10)]:  # 限制目录数量
        probe_dir_path = os.path.join(root_path, subdir)
        
        # 检查探针目录是否包含train/test子目录
        train_path = os.path.join(probe_dir_path, 'train')
        test_path = os.path.join(probe_dir_path, 'test')
        
        # 根据split参数选择train或test目录
        target_path = None
        if split == 'train' and os.path.exists(train_path):
            target_path = train_path
        elif split == 'test' and os.path.exists(test_path):
            target_path = test_path
        elif split == 'val' and os.path.exists(test_path):
            target_path = test_path  # 使用test作为验证集
        else:
            # 如果没有train/test子目录，检查是否直接包含h5文件
            try:
                probe_files = os.listdir(probe_dir_path)
                h5_files = [f for f in probe_files if f.endswith(('.h5', '.hdf5'))]
                if len(h5_files) > 0:
                    target_path = probe_dir_path
            except:
                pass
        
        if target_path is None:
            print(f"跳过目录 {subdir}: 没有找到 {split} 数据")
            continue
        
        # 检查目标路径是否包含h5文件
        try:
            h5_files = [f for f in os.listdir(target_path) if f.endswith(('.h5', '.hdf5'))]
            if len(h5_files) == 0:
                print(f"跳过空目录: {subdir}/{split}")
                continue
        except Exception as e:
            print(f"无法访问目录 {target_path}: {e}")
            continue
        
        # 为这个探针目录创建数据集配置
        subdir_config = data_config.copy()
        subdir_config['root'] = target_path

        
        # 创建数据集，split为空（因为数据已经在指定目录中）
        try:
            dataset = PatchDataset(
                subdir_config,
                split="",  # 空字符串表示直接使用root目录
                num_frames=num_frames,
                use_sequential=use_sequential,
                max_files=data_config.get('max_files', 5)
            )
            datasets.append(dataset)
            try:
                dataset_len = len(dataset)
                print(f"✓ 成功加载数据集: {subdir}/{split} ({dataset_len} 个样本)")
            except Exception as len_error:
                print(f"✗ 数据集长度计算失败 {subdir}/{split}: {len_error}")
                # 从datasets中移除这个有问题的数据集
                datasets.pop()
        except Exception as e:
            print(f"✗ 跳过有问题的数据集 {subdir}/{split}: {e}")
            import traceback
            print(f"详细错误信息: {traceback.format_exc()}")
    
    if len(datasets) == 0:
        raise ValueError("没有成功加载任何数据集")
    
    return datasets

def build_global_datasets(data_config: Dict, split: str, transform: Optional[Callable] = None) -> List[GlobalCropDataset]:
    """
    构建多个global数据集（参考build_pretrain_dataset逻辑）
    
    Args:
        data_config: 数据配置
        split: 数据集分割（train/test/val）
        transform: 数据变换函数
        
    Returns:
        数据集列表
    """
    datasets = []
    root_path = data_config['root']  # 直接使用根路径
    
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"Data directory not found: {root_path}")
    
    # 扫描所有探针类型目录（如FCC_probe, KB_probe等）
    subdirs = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    
    if len(subdirs) == 0:
        raise ValueError(f"No probe directories found in {root_path}")
    
    print(f"发现 {len(subdirs)} 个探针目录，创建混合数据集...")
    
    for subdir in subdirs[:data_config.get('max_dirs', 10)]:  # 限制目录数量
        probe_dir_path = os.path.join(root_path, subdir)
        
        # 检查探针目录是否包含train/test子目录
        train_path = os.path.join(probe_dir_path, 'train')
        test_path = os.path.join(probe_dir_path, 'test')
        
        # 根据split参数选择train或test目录
        target_path = None
        if split == 'train' and os.path.exists(train_path):
            target_path = train_path
        elif split == 'test' and os.path.exists(test_path):
            target_path = test_path
        elif split == 'val' and os.path.exists(test_path):
            target_path = test_path  # 使用test作为验证集
        else:
            # 如果没有train/test子目录，检查是否直接包含h5文件
            try:
                probe_files = os.listdir(probe_dir_path)
                h5_files = [f for f in probe_files if f.endswith(('.h5', '.hdf5'))]
                if len(h5_files) > 0:
                    target_path = probe_dir_path
            except:
                pass
        
        if target_path is None:
            print(f"跳过目录 {subdir}: 没有找到 {split} 数据")
            continue
        
        # 检查目标路径是否包含h5文件
        try:
            h5_files = [f for f in os.listdir(target_path) if f.endswith(('.h5', '.hdf5'))]
            if len(h5_files) == 0:
                print(f"跳过空目录: {subdir}/{split}")
                continue
        except Exception as e:
            print(f"无法访问目录 {target_path}: {e}")
            continue
        
        # 为这个探针目录创建数据集配置
        subdir_config = data_config.copy()
        subdir_config['root'] = target_path

        
        # 创建数据集，split为空（因为数据已经在指定目录中）
        try:
            dataset = GlobalCropDataset(
                subdir_config,
                split="",  # 空字符串表示直接使用root目录
                transform=transform,
                num_frames=1,
                max_files=data_config.get('max_files', 5)
            )
            datasets.append(dataset)
            try:
                dataset_len = len(dataset)
                print(f"✓ 成功加载数据集: {subdir}/{split} ({dataset_len} 个样本)")
            except Exception as len_error:
                print(f"✗ 数据集长度计算失败 {subdir}/{split}: {len_error}")
                # 从datasets中移除这个有问题的数据集
                datasets.pop()
        except Exception as e:
            print(f"✗ 跳过有问题的数据集 {subdir}/{split}: {e}")
            import traceback
            print(f"详细错误信息: {traceback.format_exc()}")
    
    if len(datasets) == 0:
        raise ValueError("没有成功加载任何数据集")
    
    return datasets


class PatchTransforms:
    """
    Patch数据变换集合
    """
    
    @staticmethod
    def random_flip(sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """随机翻转"""
        if torch.rand(1) > 0.5:
            # 水平翻转
            for key in ['O_patch', 'I_patch', 'P_patch', 'O_init_patch']:
                if key in sample:
                    sample[key] = torch.flip(sample[key], dims=[-1])
        
        if torch.rand(1) > 0.5:
            # 垂直翻转
            for key in ['O_patch', 'I_patch', 'P_patch', 'O_init_patch']:
                if key in sample:
                    sample[key] = torch.flip(sample[key], dims=[-2])
        
        return sample
    
    @staticmethod
    def random_rotation(sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """随机90度旋转"""
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            for key in ['O_patch', 'I_patch', 'P_patch', 'O_init_patch']:
                if key in sample:
                    sample[key] = torch.rot90(sample[key], k=k, dims=[-2, -1])
        
        return sample
    
    @staticmethod
    def add_noise(sample: Dict[str, torch.Tensor], 
                 noise_std: float = 0.01) -> Dict[str, torch.Tensor]:
        """添加高斯噪声到O_patch"""
        if 'O_patch' in sample:
            noise = torch.randn_like(sample['O_patch']) * noise_std
            sample['O_patch'] = sample['O_patch'] + noise
        
        return sample

    @staticmethod
    def random_crop(sample: Dict[str, torch.Tensor], crop_size: int) -> Dict[str, torch.Tensor]:
        """安全随机裁剪：若尺寸不足则先补零到 crop_size"""
        if 'O_patch' not in sample:
            return sample

        def pad_if_needed(t: torch.Tensor, crop_size: int):
            H, W = t.shape[-2:]
            pad_h = max(crop_size - H, 0)
            pad_w = max(crop_size - W, 0)
            if pad_h > 0 or pad_w > 0:
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                return torch.nn.functional.pad(t, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0.0)
            return t

        for key in ['O_patch', 'O_init_patch']:
            if key in sample:
                sample[key] = pad_if_needed(sample[key], crop_size)

        # 更新 H, W 后随机裁剪
        H, W = sample['O_patch'].shape[-2:]
        top = 0 if H == crop_size else random.randint(0, H - crop_size)
        left = 0 if W == crop_size else random.randint(0, W - crop_size)

        for key in ['O_patch', 'O_init_patch']:
            if key in sample:
                t = sample[key]
                sample[key] = t[..., top: top + crop_size, left: left + crop_size]

        # 确保输出恒为 crop_size
        assert sample['O_patch'].shape[-2:] == (crop_size, crop_size), f"Crop failed: {sample['O_patch'].shape}"
        return sample