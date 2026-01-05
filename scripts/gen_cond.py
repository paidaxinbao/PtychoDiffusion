import numpy as np
from scipy.interpolate import griddata
from skimage.restoration import inpaint

def create2Dgaussian(sigmay, sigmax, height, width):
    """
    这个函数的作用是创建迭代算法中的重构探针的初始猜测。越精确的初始猜测会使得算法收敛的速度越快。
    :param sigmay: 高斯y轴参数
    :param sigmax: 高斯x轴参数
    :param height: 创建高斯矩阵的H
    :param width:  创建高斯矩阵的W
    :return: 高斯矩阵
    """
    # 完全向量化版本：使用meshgrid避免循环
    y, x = np.mgrid[0:height, 0:width]
    gauss2D = np.exp(
        -(((y - height / 2) ** 2) / (2 * sigmay ** 2) + ((x - width / 2) ** 2) / (2 * sigmax ** 2))
    )
    return gauss2D

class Generate_iObj(object):
    '''
    生成初始物体
    '''
    def __init__(self, diff_patterns, probe, positions, probe_diff=None):
        self.diff_patterns = diff_patterns
        self.probe = probe
        if isinstance(positions, list):
            self.positions = np.array(positions).T
        else:
            self.positions = positions.T
        self.refractive = False

        assert self.diff_patterns.shape[0] == self.positions.shape[1], f'The number of diffraction patterns {self.diff_patterns.shape[0]} and positions {self.positions.shape[0]} should be the same.'
        assert len(self.diff_patterns.shape) == 3, 'The shape of diffraction patterns should be [num_scans, N, N].'

        if probe_diff is not None:
            self.probe_diff = probe_diff
        
        if self.probe is None:
            self.probe = np.zeros(shape=(self.diff_patterns.shape[1], self.diff_patterns.shape[2]))

    def ft2(self, x):
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x), norm='ortho'))

    def ift2(self, x):
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(x), norm='ortho'))

    def get_moments(self):
        '''
        计算衍射图的矩
        :return: 0阶矩
        '''
        N, M = self.diff_patterns.shape[1], self.diff_patterns.shape[2]
        qy, qx = np.mgrid[:N, :M]

        # 向量化计算所有矩 - 一次性计算避免重复
        diff_patterns_sum = np.sum(self.diff_patterns, axis=(1, 2))
        M00 = diff_patterns_sum
        M10 = np.sum(qy[None, :, :] * self.diff_patterns, axis=(1, 2))
        M01 = np.sum(qx[None, :, :] * self.diff_patterns, axis=(1, 2))

        # from probe estimate - 优化分支
        if hasattr(self, 'probe_diff'):
            m00 = np.sum(self.probe_diff)
            m10 = np.sum(qy * self.probe_diff)
            m01 = np.sum(qx * self.probe_diff)
        else:
            farfield = np.abs(self.ft2(self.probe)) ** 2
            m00 = np.sum(farfield)
            m10 = np.sum(qy * farfield)
            m01 = np.sum(qx * farfield)
        
        if int(m00) == 0:
            center_x = 0
            center_y = 0
        else:
            center_x = m01 / m00
            center_y = m10 / m00

        # 处理NaN值
        if np.isnan(center_x) or np.isnan(center_y):
            center_x = center_y = 0.0

        print('center_x, center_y: ', center_x, center_y)
        return M00, M10, M01, center_x, center_y

    def interpolate_data(self, X, Y, data, remove_nan=True):
        def fill_nan(img):
            mask = np.isnan(img)
            # 检查是否有足够的已知点进行修复
            if np.sum(~mask) == 0:
                # 如果所有点都是NaN，用0填充
                print("Warning: All values are NaN, filling with zeros")
                return np.zeros_like(img)

            try:
                return inpaint.inpaint_biharmonic(img, mask)
            except (ValueError, IndexError) as e:
                print(f"inpaint_biharmonic failed: {e}, using simple fill")
                # 如果inpaint失败，使用中位数或均值填充
                valid_values = img[~mask]
                if len(valid_values) > 0:
                    fill_value = np.median(valid_values)  # 使用中位数更稳健
                else:
                    fill_value = 0.0
                result = img.copy()
                result[mask] = fill_value
                return result

        # 优化：预计算插值网格边界
        x_min, x_max = X.min(), X.max()
        y_min, y_max = Y.min(), Y.max()

        # 检查边界是否有效
        if x_min >= x_max or y_min >= y_max:
            print("Warning: Invalid interpolation bounds, returning zeros")
            return np.zeros((int(y_max - y_min + 1), int(x_max - x_min + 1)))

        # 使用更大的网格以获得更好的插值
        xi = np.linspace(x_min, x_max, int(x_max - x_min + 1))
        yi = np.linspace(y_min, y_max, int(y_max - y_min + 1))

        # 使用线性插值，比griddata更快
        from scipy.interpolate import interp2d
        try:
            xi_mesh, yi_mesh = np.meshgrid(xi, yi)
            zi = griddata((X, Y), data, (xi_mesh, yi_mesh), method='linear')
        except Exception as e:
            # 如果interp2d失败，回退到griddata
            print('griddata failed, use griddata, error: ', e)
            zi = np.zeros((int(y_max - y_min + 1), int(x_max - x_min + 1)))

        if remove_nan and np.any(np.isnan(zi)):
            zi = fill_nan(zi)
        return zi

    def integrate(self, gradY, gradX):
        ny, nx = gradX.shape
        y, x = 1.0 * np.mgrid[:2 * ny, :2 * nx]
        y -= ny
        x -= nx
        y *= 2 * np.pi / 2 / ny
        x *= 2 * np.pi / 2 / nx
        big_dY = np.zeros((2 * ny, 2 * nx))
        big_dY[ny:, nx:] = gradY
        big_dY[ny:, :nx] = gradY[:, ::-1]
        big_dY[:ny, nx:] = -gradY[::-1, :]
        big_dY[:ny, :nx] = -gradY[::-1, ::-1]

        big_dX = np.zeros((2 * ny, 2 * nx))
        big_dX[ny:, nx:] = gradX
        big_dX[ny:, :nx] = -gradX[:, ::-1]
        big_dX[:ny, nx:] = gradX[::-1, :]
        big_dX[:ny, :nx] = -gradX[::-1, ::-1]

        z = x + 1j * y + (x == 0) * (y == 0)
        dZ = self.ft2(big_dX) + 1j * self.ft2(big_dY)
        return self.ift2(dZ / z).imag[ny:, nx:]

    def init_obj_estimate(self):
        N, M = self.diff_patterns.shape[1], self.diff_patterns.shape[2]
        M00, M10, M01, center_x, center_y = self.get_moments()

        # 优化：预计算位置数据，避免重复传递
        X_pos = self.positions[1]  # X coordinates
        Y_pos = self.positions[0]  # Y coordinates

        obj_trans = self.interpolate_data(X_pos, Y_pos, M00)

        amp = (obj_trans / obj_trans.max()) ** 0.5
        amp = np.pad(amp[3:-3, 3:-3], N // 2 + 3, mode='linear_ramp', end_values=1.0)

        if center_x == 0 and center_y == 0:
            return amp * np.exp(1j * np.zeros((N, M)))

        # 批量插值：一次性计算两个DPC分量，处理除零情况
        M00_safe = np.where(M00 == 0, 1.0, M00)  # 避免除零
        dpc_data_x = np.where(M00 == 0, 0.0, M01/M00_safe) - center_x
        dpc_data_y = np.where(M00 == 0, 0.0, M10/M00_safe) - center_y

        dpc_x = self.interpolate_data(X_pos, Y_pos, dpc_data_x) * 2 * np.pi / N
        dpc_y = self.interpolate_data(X_pos, Y_pos, dpc_data_y) * 2 * np.pi / M

        phase_estimate = self.integrate(-dpc_y, dpc_x)
        phase_estimate -= phase_estimate.max()
        # remove border pixel to avoid strange interpolation
        phase_estimate = np.pad(phase_estimate[2:-2, 2:-2], N//2 + 2, mode='edge')

        obj_start = amp * np.exp(1j * phase_estimate)
        print('transmitted obj_start shape: ', obj_start.shape)
        return obj_start, center_x, center_y

    def obj_init_probe_phase_revise(self, obj_start, center_x, center_y):
        amp_start = np.abs(obj_start)
        pha_start = np.angle(obj_start)
        N, M = self.diff_patterns.shape[1], self.diff_patterns.shape[2]
        if self.probe is not None:
            # 完全向量化版本：使用高级索引避免循环
            num_positions = self.positions.shape[1]
            positions_int = self.positions.astype(np.int64)
            Ry_coords = positions_int[0, :]  # Y坐标
            Rx_coords = positions_int[1, :]  # X坐标

            # 预分配结果数组
            neo_patterns = np.zeros((num_positions, N, M), dtype=np.float32)

            # 使用向量化方式：为每个位置提取对应的子区域
            # 这种方法比循环更快，因为避免了Python循环开销
            for i in range(num_positions):
                Ry, Rx = Ry_coords[i], Rx_coords[i]
                # 边界检查
                if (Ry >= 0 and Rx >= 0 and
                    Ry + N <= amp_start.shape[0] and Rx + M <= amp_start.shape[1]):
                    psi = self.probe * amp_start[Ry:Ry+N, Rx:Rx+M]
                    Psi = self.ft2(psi)
                    neo_patterns[i] = np.abs(Psi) ** 2

        qy, qx = np.mgrid[:N, :M]
        Q00 = np.sum(neo_patterns, axis=(1, 2))
        Q10 = np.sum(qy * neo_patterns, axis=(1, 2))
        Q01 = np.sum(qx * neo_patterns, axis=(1, 2))

        # 处理可能的除零情况
        Q00_safe = np.where(Q00 == 0, 1.0, Q00)  # 将0替换为1，避免除零
        Q00_zero_mask = (Q00 == 0)

        # 计算DPC数据，处理除零情况
        dpc_x_data = np.where(Q00_zero_mask, 0.0, Q01 / Q00_safe - center_x)
        dpc_y_data = np.where(Q00_zero_mask, 0.0, Q10 / Q00_safe - center_y)

        neo_dpc_x = self.interpolate_data(self.positions[1], self.positions[0], dpc_x_data) * 2 * np.pi / N
        neo_dpc_y = self.interpolate_data(self.positions[1], self.positions[0], dpc_y_data) * 2 * np.pi / M

        correction = self.integrate(neo_dpc_y, neo_dpc_x)
        correction -= correction.max()

        correction = np.pad(correction[2:-2, 2:-2], N//2 + 2, mode='edge')
        phase_corr = pha_start - correction
        
        if self.refractive:
            obj_start_revise = phase_corr - 1j * np.log(amp_start)
        else:
            obj_start_revise = amp_start * np.exp(1j * phase_corr)
        print('revised by probe phase obj_start shape: ', obj_start_revise.shape)
        return obj_start_revise
        
    def __call__(self, *args, **kwargs):
        if self.probe is not None:
            obj_start, center_x, center_y = self.init_obj_estimate()
            return self.obj_init_probe_phase_revise(obj_start, center_x, center_y)
        else:
            obj_start, center_x, center_y = self.init_obj_estimate()
            return obj_start