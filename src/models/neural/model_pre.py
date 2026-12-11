import torch.nn as nn
import numpy as np
from scipy.signal import savgol_filter


class SpectralPreprocessor(nn.Module):
    """
    负责光谱数据的预处理：Savitzky-Golay 滤波与重采样。
    替代原 FilterResampler。
    """

    def __init__(
            self,
            window_size=11,
            poly_order=2,
            resampling_rate=1,
            target_len=2151,  # 原 spec_len
            output_len=2160,  # 原 total_len
            **kwargs  # 接收无用的 endpoint 参数以保持接口兼容
    ):
        super().__init__()
        self.cfg = {
            'win': window_size,
            'poly': poly_order,
            'rate': resampling_rate,
            'tgt_len': target_len,
            'out_len': output_len
        }

    def forward(self, batch_data):
        # batch_data structure: [Batch, Length]
        # 预分配内存
        batch_size = len(batch_data)
        processed_data = np.zeros((batch_size, self.cfg['tgt_len']), dtype=np.float32)

        for idx, record in enumerate(batch_data):
            # 1. 清洗数据 (Remove NaN)
            clean_record = record[~np.isnan(record)]

            # 2. 滤波与重采样 pipeline
            filtered_signal = self._apply_sg_filter(clean_record)
            resampled_signal = self._apply_resample(filtered_signal)

            processed_data[idx] = resampled_signal

        # 3. 零填充至最终长度
        padding_size = self.cfg['out_len'] - self.cfg['tgt_len']
        if padding_size > 0:
            return np.pad(
                processed_data,
                pad_width=((0, 0), (0, padding_size)),
                mode='constant',
                constant_values=0
            )
        return processed_data

    def _apply_sg_filter(self, data_row):
        # 解包头部元数据: start, end, len, data...
        wv_start, wv_end, points_count = data_row[:3]
        intensities = data_row[3:]

        # 动态计算采样率
        sample_rate = (wv_end - wv_start + 1) / points_count

        # 根据采样率选择滤波参数 (逻辑保持不变)
        if sample_rate <= 1.1:
            w_size, p_order = 21, 2
        elif sample_rate >= 9.9:
            w_size, p_order = 5, 2
        else:
            w_size, p_order = 11, 2

        # 构建波长轴
        wavelengths = np.linspace(wv_start, wv_end, intensities.shape[0])

        # 分离 UV 和 可见光区域
        uv_mask = wavelengths < 350

        # 仅对非 UV 区域滤波
        vis_filtered = savgol_filter(intensities[~uv_mask], w_size, p_order)

        # 拼接回结果
        return np.concatenate([intensities[uv_mask], vis_filtered]).astype(np.float32)

    def _apply_resample(self, data_row):
        wv_start, wv_end = data_row[0], data_row[1]
        intensities = data_row[3:]

        # 原始 vs 目标坐标轴
        orig_axis = np.linspace(wv_start, wv_end, intensities.shape[0])
        target_axis = np.linspace(wv_start, wv_end, self.cfg['tgt_len'])

        # 线性插值
        return np.interp(target_axis, orig_axis, intensities).astype(np.float32)