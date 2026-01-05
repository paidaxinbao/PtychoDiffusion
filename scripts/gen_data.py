import matplotlib.pyplot as plt
import numpy as np
import os
import h5py
import sys
import datetime
import random
from scipy.ndimage import zoom

import ptypy
from ptypy import utils as u
from ptypy.core import View, Container, Storage, Base, POD
from ptypy.core import xy
from ptypy.core.classes import DEFAULT_ACCESSRULE
from ptypy.core import geometry

from src.gen_cond import Generate_iObj

class PtychographySimulator(Base):
    """Ptychography数据模拟器"""
    
    def __init__(self, probe_root_path, obj_root_path, probe_type=None, mode='train'):
        super().__init__()
        self.CType = np.complex64
        self.FType = np.float32

        self.probe_root_path = probe_root_path
        self.obj_root_path = obj_root_path
        self.probe_type = probe_type
        # mode
        self.mode = mode
        # 初始化容器
        self.probe = None
        self.obj = None
        self.obj_init = None
        self.exit = None
        self.diff = None
        self.mask = None
        # 扫描步长信息
        step_list = [s for s in range(6, 13)]
        self.steps = step_list[np.random.randint(0, len(step_list))]
        self.spacing = None
        self.extent = None
        # 保存参数
        self.verbose = True
    
    def setup_geometry(self, energy=6.2, distance=0.5, psize=55e-6, shape=(256, 256), 
                       propagation='farfield'):
        """设置几何参数"""
        geo_param = u.Param()
        geo_param.energy = energy  # keV
        geo_param.distance = distance  # m
        geo_param.psize = psize  # m
        geo_param.shape = shape
        geo_param.propagation = propagation
        geo_param.ffttype = 'numpy'
        
        self.geometry = geometry.Geo(owner=self, pars=geo_param)
        
        if self.verbose:
            fov_size = self.geometry.shape * self.geometry.resolution
            print(f'Geometry resolution: {self.geometry.resolution}')
            print(f'FOV size: {fov_size[0]*1e-3} mm x {fov_size[1]*1e-3} mm')
            print(f'Geometry shape: {self.geometry.shape}')
            print(f'Geometry distance: {self.geometry.distance}')
            print(f'Geometry energy: {self.geometry.energy}')
            print(f'Geometry psize: {self.geometry.psize}')
            print(f'Geometry propagator: {self.geometry.propagator}')
            print(self.geometry.propagator.fft)
        
        return self.geometry
    
    @staticmethod
    def calculate_fwhm_with_hilbert(img):
        """
        img : 2D array, abs of probe

        returns:
        fwhm : float, full width at half maximum

        usage:
        img = np.abs(mat['probe_G1'])
        fwhm = calculate_fwhm_with_hilbert(img)
        """
        from scipy.interpolate import interp1d
        from scipy.signal import hilbert
        center_y, center_x = np.unravel_index(np.argmax(img), img.shape)
        print(center_y, center_x, img[center_y, center_x])
        center_y, center_x = img.shape[0] // 2, img.shape[1] // 2
        horizontal_profile = img[center_y, :]
        vertical_profile = img[:, center_x]
        fwhm_sum = 0.0
        for i in range(2):
            if i == 0:
                profile = horizontal_profile
            else:
                profile = vertical_profile
            analytic_signal = hilbert(profile-np.mean(profile))
            envelope = np.abs(analytic_signal)+ np.mean(profile)
            baseline = np.min(envelope)
            envelope_clean = envelope - baseline
            max_envelope = np.max(envelope_clean)
            y_hm = max_envelope / 2 + baseline
            x = np.arange(len(profile))
            f = interp1d(x, envelope, bounds_error=False, fill_value=baseline)
            crossing_indices = np.where(envelope >= y_hm)[0]
            if len(crossing_indices) == 0:
                fwhm = 0.0
            else:
                x_left = x[crossing_indices[0]]
                x_right = x[crossing_indices[-1]]
                fwhm = x_right - x_left
            fwhm_sum += fwhm
        fwhm_sum /= 2
        return fwhm_sum

    @staticmethod    
    def calculate_fwm(img):
        """
        img : 2D array,abs of probe
    
        returns:
        fwm : float, full width at half maximum
    
        usage:
        img = np.abs(mat['probe_G1'])
        fwm = calculate_fwm(img)
        """
        from scipy.integrate import cumulative_trapezoid as cumtrapz
        center_y, center_x = np.unravel_index(np.argmax(img), img.shape)
        print(center_y, center_x, img[center_y, center_x])
        center_y, center_x = img.shape[0] // 2, img.shape[1] // 2
        horizontal_profile = img[center_y, :]
        vertical_profile = img[:, center_x]
        x = np.arange(len(horizontal_profile))
        width_sum = 0.0
        for i in range(2):
            if i ==0:
                y = horizontal_profile
            else:
                y = vertical_profile
            #print(np.max(y), np.min(y))
            y_base = np.mean(np.concatenate([y[:50], y[-50:]]))
            print(y_base)
            #baseline_fitter = Baseline(x_data=x)
    
            smoothed_y = y - y_base
    
            # 计算峰面积（积分）
            area = np.trapz(smoothed_y, x)
    
            # 确定峰高（基线到峰顶的高度）
            peak_height = np.max(smoothed_y)
    
            # 方法1：积分宽度公式（全宽 = 面积 / 峰高）
            total_width_integral = 2*area / peak_height
    
            # 方法2：累积百分比区间法
            cumulative = cumtrapz(smoothed_y, x, initial=0)  # 累积积分
            cumulative_normalized = cumulative / cumulative[-1]  # 归一化到 [0,1]
    
            # 定义累积百分比阈值（如5%和95%）
            lower_threshold = 0.05
            upper_threshold = 0.95
    
            # 找到对应的x值
            idx_lower = np.argmax(cumulative_normalized >= lower_threshold)
            x_start = x[idx_lower]
    
            idx_upper = np.argmax(cumulative_normalized >= upper_threshold)
            x_end = x[idx_upper]
    
            total_width_percentile = x_end - x_start
            width_sum += total_width_percentile
        width_sum /= 2
        print("full width is ",width_sum)
        return width_sum

    def load_probe(self, probe_path=None, photon_count=1, plot=False):
        """
        加载探针
        probe_path: endwith '.npy' or None
        
        """
        self.probe = Container(self, 'Cprobe', data_type='complex')
        if probe_path.endswith('.npy'):
            probe_data = np.load(probe_path)
        elif probe_path is None:
            probe_list = os.listdir(self.probe_root_path)
            probe_list = [p for p in probe_list if p.endswith('.npy') and p.startswith('probe')]
            # random choose one probe
            
            probe_data = np.load(os.path.join(self.probe_root_path, probe_list[np.random.randint(0, len(probe_list))]))

        # 计算探针FWHM，然后计算步长等信息
        #fwhm = self.calculate_fwhm_with_hilbert(np.abs(probe_data))
        fwh = self.calculate_fwm(np.abs(probe_data))
        print('FWH: ', fwh)
        self.spacing = fwh * self.geometry.resolution

        pr_shape = (1, ) + tuple(self.geometry.shape)
        pr = self.probe.new_storage(shape=pr_shape, psize=self.geometry.resolution)
        pr.fill(probe_data)
        
        if photon_count > 0:
            pr.data *= np.sqrt(photon_count / np.sum(pr.data * pr.data.conj()))
            if self.verbose:
                print(f"Probe norm: {u.norm2(pr.data)}")
        
        #plt.subplot(121)
        #plt.imshow(np.abs(pr.data[0]))
        #plt.subplot(122)
        #plt.imshow(np.angle(pr.data[0]))
        #plt.show()
        # 检查传播和模式
        if plot:
            if self.verbose:
                print("显示探针图像...")
            fig = u.plot_storage(pr, 0)
            
            ill = pr.data[0]
            propagated_ill = self.geometry.propagator.fw(ill)
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111)
            im = ax.imshow(np.log10(np.abs(propagated_ill) + 1e-6))
            plt.colorbar(im)
            plt.title("Propagated probe (log10)")
            plt.show()
        
        return self.probe
    
    def setup_scan_positions(self, scan_mode='round', overlap_rate=(75, 50, 25, 0)):
        """设置扫描位置"""
        assert scan_mode in ['round', 'raster', 'spiral'], f"不支持的扫描模式: {scan_mode}"
        pos_params = u.Param()
        overlap_rate = overlap_rate[np.random.randint(0, len(overlap_rate))]
        if scan_mode == 'round':
            pos_params.model = scan_mode
            pos_params.spacing = self.spacing * (1 + overlap_rate / 100)
            #pos_params.spacing = self.spacing * 0.2
            pos_params.extent = self.extent
            pos_params.steps = self.steps * 2
        elif scan_mode == 'raster':
            pos_params.model = scan_mode
            pos_params.spacing = self.spacing * (1 + overlap_rate / 100)
            #pos_params.spacing = self.spacing * 0.2
            pos_params.extent = self.extent
            pos_params.steps = self.steps
        elif scan_mode == 'spiral':
            pass
        
        print(f'scan_mode: {scan_mode}, overlap_rate: {overlap_rate}, spacing: {pos_params.spacing}, steps: {pos_params.steps}')
        self.positions = xy.from_pars(pos_params)
        if self.verbose:
            print(f"生成了 {len(self.positions)} 个扫描位置")
            
        return self.positions
    
    def load_object(self, obj_path=None, plot=False):
        """加载物体"""
        self.obj = Container(self, 'Cobj', data_type='complex')
        oar = View.DEFAULT_ACCESSRULE.copy()
        oar.storageID = 'S00'
        oar.psize = self.geometry.resolution
        oar.layer = 0
        oar.shape = self.geometry.shape
        oar.active = True

        # 为每个位置创建视图
        for pos in self.positions:
            r = oar.copy()
            r.coord = pos
            View(self.obj, None, r)
        
        # 重新格式化对象容器
        self.obj.reformat()
        
        if self.verbose:
            print(self.obj.formatted_report())

        # 加载物体数据
        if obj_path is not None and obj_path.endswith('.npy'):
            obj_data = np.load(obj_path)
        elif obj_path is not None and obj_path.endswith(('.jpg', '.png', '.jpeg', '.JPEG')):
            obj_data = plt.imread(obj_path)
        elif obj_path is None:
            obj_list = os.listdir(self.obj_root_path)
            obj_list = [o for o in obj_list if o.endswith(('.jpg', '.png', '.jpeg', '.JPEG'))]
            obj_data = plt.imread(os.path.join(self.obj_root_path, obj_list[np.random.randint(0, len(obj_list))]))
        if len(obj_data.shape) == 3:
            f1 = 0.299 * obj_data[:, :, 0] + 0.587 * obj_data[:, :, 1] + 0.114 * obj_data[:, :, 2]
            f2 = f1
            f1 = f1 / np.max(f1) * 0.5
            f2 = (f2 - np.min(f2)) / (np.max(f2) - np.min(f2)) * 2 - 1
            obj_data = f1 * np.exp(1j * f2 * np.pi)
        else:
            f1 = obj_data
            f2 = f1
            f1 = f1 / np.max(f1) * 0.5
            f2 = (f2 - np.min(f2)) / (np.max(f2) - np.min(f2)) * 2 - 1
            obj_data = f1 * np.exp(1j * f2 * np.pi)
        
        # 缩放物体数据
        storage = self.obj.storages['S00']
        shapeX, shapeY = storage.shape[-2:]
        obj_data = zoom(obj_data, (shapeX / obj_data.shape[0], shapeY / obj_data.shape[1]), order=0)
        storage.fill(obj_data)
        
        # 提取扫描位置
        pixel_pos = []
        self.scan_parts = []
        
        for view in storage.views:
            dcoord = view.dcoord
            scan_part = view.data
            self.scan_parts.append(scan_part)
            pixel_pos.append(dcoord)
        pixel_pos = np.array(pixel_pos)
        
        # 绘制物体和扫描路径
        if plot:
            plt.figure(figsize=(10, 8))
            plt.imshow(np.abs(storage.data)[0])
            plt.plot(pixel_pos[:, 0], pixel_pos[:, 1], 'ro-')
            plt.title("Object and scan path")
            plt.colorbar()
            plt.show()
        
        return self.obj, self.scan_parts
    
    def initialize_containers(self):
        """初始化其他容器"""
        self.exit = Container(self, 'Cexit', data_type='complex')
        self.diff = Container(self, 'Cdiff', data_type='real')
        self.mask = Container(self, 'Cmask', data_type='real')
    
    def create_pods(self):
        """创建POD(数据处理单元)"""
        objviews = list(self.obj.views.values())
        obview = objviews[0]

        # 设置探针视图
        probe_ar = View.DEFAULT_ACCESSRULE.copy()
        probe_ar.psize = self.geometry.resolution
        probe_ar.shape = self.geometry.shape
        probe_ar.active = True
        probe_ar.storageID = 'S0000'
        prview = View(self.probe, None, probe_ar)

        # 设置出射波视图
        exit_ar = probe_ar.copy()
        exit_ar.layer = 0
        exit_ar.active = True
        exview = View(self.exit, None, exit_ar)

        # 设置衍射图样视图和掩码
        diff_ar = probe_ar.copy()
        diff_ar.layer = 0
        diff_ar.active = True
        diff_ar.psize = self.geometry.psize
        mask_ar = diff_ar.copy()
        maview = View(self.mask, None, mask_ar)
        diview = View(self.diff, None, diff_ar)

        # 创建第一个POD
        self.pods = []
        views = {'probe': prview, 'obj': obview, 'exit': exview, 'diff': diview, 'mask': maview}
        pod = POD(self, ID=None, views=views, geometry=self.geometry)
        self.pods.append(pod)

        # 计算第一个衍射图样
        pod.exit = pod.probe * pod.object
        exit_storage = list(self.exit.storages.values())[0]
        
        pod.diff = np.abs(pod.fw(pod.exit)) ** 2
        diff_storage = list(self.diff.storages.values())[0]
        
        # 为其余位置创建POD
        for i, objview in enumerate(objviews[1:], 1):
            if self.verbose and i % 20 == 0:
                print(f"正在处理POD {i}/{len(objviews)-1}")
                
            prview = View(self.probe, None, probe_ar)
            exit_ar.layer += 1
            diff_ar.layer += 1
            exview = View(self.exit, None, exit_ar)
            maview = View(self.mask, None, mask_ar)
            diview = View(self.diff, None, diff_ar)
            views = {'probe': prview, 'obj': objview, 'exit': exview, 'diff': diview, 'mask': maview}
            pod = POD(self, ID=None, views=views, geometry=self.geometry)
            self.pods.append(pod)
        
        # 重新格式化所有容器
        for C in [self.mask, self.exit, self.diff, self.probe]:
            C.reformat()
            
        return self.pods
    
    def calculate_diffraction(self, add_noise=False, plot=False):
        """计算所有衍射图样"""
        self.diff_frames = []
        self.target_frames = []
        self.pod_positions = []
        self.pod_dpositions = []
        
        diff_2 = []
        scale_lst = []
        
        for i, pod in enumerate(self.pods):
            if self.verbose and i % 20 == 0:
                print(f"计算衍射图样 {i+1}/{len(self.pods)}")
                
            pod.exit = pod.probe * pod.object
            #pod.diff = np.abs(pod.fw(pod.exit))**2
            temp = pod.geometry.propagator.post_fft * np.fft.fft2(pod.geometry.propagator.pre_fft * np.array(pod.exit))
            pod.diff = np.abs(temp) ** 2
            
            if add_noise:
                pod.diff = np.random.poisson(pod.diff)
                
            pod.mask = np.ones_like(pod.diff)
            
            # 收集数据
            self.diff_frames.append(pod.diff)
            self.target_frames.append(pod.object)
            self.pod_positions.append(pod.ob_view.coord)
            self.pod_dpositions.append(pod.ob_view.dcoord)
            if pod.ob_view.dcoord.any() < 0:
                raise ValueError(f'dcoord < 0, dcoord: {pod.ob_view.dcoord}')
        
        if plot:
            diff_storage = list(self.diff.storages.values())[0]
            fig = u.plot_storage(diff_storage, fignum=8, slices=':3,:,:', modulus='log')
            plt.title("Diffraction example")
            plt.show()
        
        # 转换为numpy数组
        self.diff_frames = np.array(self.diff_frames)
        self.target_frames = np.array(self.target_frames)
        self.pod_positions = np.array(self.pod_positions)
        
        return self.diff_frames, self.target_frames, self.pod_positions
    
    def generate_obj_init(self):
        """生成初始物体"""
        probe = self.probe.storages['S00'].data[0]
        print("generate obj_init, probe shape: ", probe.shape)
        obj_init_gen = Generate_iObj(self.diff_frames, probe, self.pod_dpositions)
        self.obj_init = obj_init_gen()
        return self.obj_init
    
    def save_to_hdf5(self, save_path='./', filename=None):
        """保存数据到HDF5文件"""
        os.makedirs(save_path, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'experiment_{timestamp}.h5'
        else:
            filename = f'experiment_{filename}.h5'
        
        file_path = os.path.join(save_path, filename)
        
        if self.verbose:
            print(f"保存数据到 {file_path}")
        
        with h5py.File(file_path, 'w') as f:
            # 创建数据组
            frames_group = f.create_group('data')
            obj_frames_group = f.create_group('target')
            object_fov = f.create_group('Object_fov')
            pos_group = f.create_group('positions')
            meta_data = f.create_group('meta')
            resolution_group = f.create_group('resolution')

            # 创建初始物体组
            obj_init_group = f.create_group('Object_init')

            # 保存meta数据
            meta_data.create_dataset('energy', data=self.geometry.energy)
            meta_data.create_dataset('distance', data=self.geometry.distance)
            meta_data.create_dataset('psize', data=self.geometry.psize)
            meta_data.create_dataset('probe_type', data=self.probe_type)
            
            # 保存resolution数据
            resolution_group.create_dataset('obj_psize', data=self.geometry.resolution)
            
            # 保存位置信息
            pos_group.create_dataset('positions', data=self.pod_dpositions)
            
            # 创建有效帧的标记
            if self.mode == 'test':
                valid_frames = np.ones(len(self.diff_frames), dtype=bool)
                f.create_dataset('valid_frames', data=valid_frames)
            
            # 保存衍射图样
            if self.probe_type is None:
                probe_type = 'complex'
            else:
                probe_type = self.probe_type
            if self.mode == 'test':
                for j, frame in enumerate(self.diff_frames):
                    frames_group.create_dataset(f'frame{j}', data=frame)
            frames_group.attrs['probe_type'] = probe_type

            # 保存目标图像
            # if self.mode == 'test':
            #     for k, frame in enumerate(self.target_frames):
            #         obj_frames_group.create_dataset(f'frame{k}', data=frame)
            obj_frames_group.attrs['probe_type'] = probe_type
            
            # 保存完整物体
            obj_data = self.obj.storages['S00'].data[0]
            object_fov.create_dataset('Object_fov', data=obj_data)

            # 保存初始物体
            self.obj_init = self.generate_obj_init()
            obj_init_group.create_dataset('Object_init', data=self.obj_init)
            
        return file_path

def main(obj_path, probe_path, save_path='./output', probe_type=None,
         energy=6.2, distance=0.5, psize=55e-6, shape=(256, 256),
         scan_mode='round', photon_count=1e6, add_noise=False, plot=False, verbose=False, index=None, mode='train'):
    """
    主函数：生成并保存叠层成像数据
    
    参数:
        obj_path (str): 物体图像路径
        probe_path (str): 探针图像路径
        save_path (str): 保存路径
        energy (float): 能量 (keV)
        distance (float): 距离 (m)
        psize (float): 像素大小 (m)
        shape (tuple): 图像形状
        scan_mode (str): 扫描模式 ('round', 'raster', 'spiral')
        photon_count (float): 光子数
        add_noise (bool): 是否添加泊松噪声
        plot (bool): 是否显示图像
        verbose (bool): 是否显示详细信息
        mode (str): 模式 ('train', 'test')
    返回:
        str: 保存的文件路径
    """
    # 初始化模拟器
    simulator = PtychographySimulator(obj_root_path=obj_path, probe_root_path=probe_path, probe_type=probe_type, mode=mode)
    simulator.verbose = verbose
    
    # 步骤1: 设置几何参数
    if verbose:
        print("步骤1: 设置几何参数...")
    simulator.setup_geometry(energy, distance, psize, shape, 'farfield')
    
    # 步骤2: 加载探针
    if verbose:
        print("步骤2: 加载探针...")
    simulator.load_probe(probe_path=probe_path, photon_count=photon_count, plot=plot)
    
    # 步骤3: 设置扫描位置
    if verbose:
        print("步骤3: 设置扫描位置...")
    simulator.setup_scan_positions(scan_mode)
    
    # 步骤4: 加载物体
    if verbose:
        print("步骤4: 加载物体...")
    simulator.load_object(obj_path=obj_path, plot=plot)
    
    # 步骤5: 初始化其他容器
    if verbose:
        print("步骤5: 初始化容器...")
    simulator.initialize_containers()
    
    # 步骤6: 创建PODs
    if verbose:
        print("步骤6: 创建数据处理单元...")
    simulator.create_pods()
    
    # 步骤7: 计算衍射图样
    if verbose:
        print("步骤7: 计算衍射图样...")
    simulator.calculate_diffraction(add_noise, plot)
    
    # 步骤8: 保存到HDF5
    if verbose:
        print("步骤8: 保存数据...")
    file_path = simulator.save_to_hdf5(save_path, index)
    
    if verbose:
        print(f"完成! 数据已保存到 {file_path}")
    
    return file_path

if __name__ == "__main__":
    # TODO: 修改为本地存放自然图像（如 ImageNet 或 COCO）的路径
    obj_root_path = './data/natural_images/' 
    if not os.path.exists(obj_root_path):
        print(f"警告: 找不到物体图像路径 {obj_root_path}，请修改 scripts/gen_data.py 中的 obj_root_path")
    
    # TODO: 修改为本地存放探针数据的路径
    probe_root_path = './data/probes/'
    if not os.path.exists(probe_root_path):
        print(f"警告: 找不到探针路径 {probe_root_path}，请修改 scripts/gen_data.py 中的 probe_root_path")
    
    obj_list = []
    if os.path.exists(obj_root_path):
        obj_list = os.listdir(obj_root_path)
        obj_list = [o for o in obj_list if o.endswith(('.jpg', '.png', '.jpeg', '.JPEG'))]
    
    probe_list = []
    if os.path.exists(probe_root_path):
        for p_name in os.listdir(probe_root_path):
            if any(key in p_name for key in ['KB', 'FCC', 'dls']):
                probe_list.append(p_name)
    
    param_dict = {
        'KB': {
            'energy': 10.000015611091833,
            'distance': 3.62,
            'psize': 75e-6,
            'shape': (512, 512),
            'probe_type': 'KB_probe'
        },
        'FCC': {
            'energy': 6.2,
            'distance': 5.268,
            'psize': 75e-6,
            'shape': (512, 512),
            'probe_type': 'FCC_probe'
        },
        'dls': {
            'energy': 709.989e-3,
            'distance': 0.072,
            'psize': 11e-6,
            'shape': (512, 512),
            'probe_type': 'dls_probe'
        }
    }
    
    Num_obj_to_generate = 300
    Num_obj_to_generate_for_test = 5
    for i in range(Num_obj_to_generate):
#    for i in range(1, Num_obj_to_generate+1):
        save_path = './pt'
        obj_path = os.path.join(obj_root_path, obj_list[i])
        if i % 3 == 0:
            probe_path = os.path.join(probe_root_path, probe_list[0])
            key = probe_list[0].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        elif i % 3 == 1:
            probe_path = os.path.join(probe_root_path, probe_list[1])
            key = probe_list[1].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        else:
            probe_path = os.path.join(probe_root_path, probe_list[2])
            key = probe_list[2].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        
        print(f'正在生成第{i}个物体，探针类型为{probe_type}')
        main(
            obj_path=obj_path,
            probe_path=probe_path,
            probe_type=probe_type,
            save_path=save_path,
            energy=energy,
            distance=distance,
            psize=psize,
            shape=shape,
            scan_mode=scan_mode,
            photon_count=1e6,
            add_noise=False,
            plot=False,
            verbose=False,
            index=i,
            mode='train'
        )

    for i in range(Num_obj_to_generate_for_test):
        save_path = './pt'
        obj_path = os.path.join(obj_root_path, obj_list[i])
        if i % 3 == 0:
            probe_path = os.path.join(probe_root_path, probe_list[0])
            key = probe_list[0].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        elif i % 3 == 1:
            probe_path = os.path.join(probe_root_path, probe_list[1])
            key = probe_list[1].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        else:
            probe_path = os.path.join(probe_root_path, probe_list[2])
            key = probe_list[2].split('_')[1].split('.')[0]
            energy = param_dict[key]['energy']
            distance = param_dict[key]['distance']
            psize = param_dict[key]['psize']
            shape = param_dict[key]['shape']
            scan_mode = random.choice(['round', 'raster'])
            probe_type = param_dict[key]['probe_type']
            save_path = os.path.join(save_path, probe_type)
        print(f'正在生成第{i}个测试物体，探针类型为{probe_type}')
        main(
            obj_path=obj_path,
            probe_path=probe_path,
            probe_type=probe_type,
            save_path=save_path,
            energy=energy,
            distance=distance,
            psize=psize,
            shape=shape,
            scan_mode=scan_mode,
            photon_count=1e6,
            add_noise=False,
            plot=False,
            verbose=False,
            index=i,
            mode='test'
        )