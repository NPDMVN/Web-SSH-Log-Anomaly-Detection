"""Quy ước số và cách trình bày biểu đồ trong báo cáo."""
import re
from matplotlib.ticker import ScalarFormatter, FuncFormatter


def dinh_dang_so(chuoi):
    """Đổi phân cách phần nghìn và phần thập phân trong nhãn số."""
    return re.sub(r'(?<=\d)[,.](?=\d)', lambda m: ',' if m[0] == '.' else '.', chuoi)


def luu_hinh(fig, tep):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(
                    lambda x, _: format(x, '.5g').replace('.', ',').replace('-', '−')))
        labels = list(ax.texts) + [ax.xaxis.label, ax.yaxis.label]
        if ax.get_legend() is not None:
            labels.extend(ax.get_legend().get_texts())
        for label in labels:
            label.set_text(dinh_dang_so(label.get_text()).replace("-0,00", "0,00") if label.get_text() == "-0.00" else dinh_dang_so(label.get_text()))
        ax.tick_params(axis="both", length=3, color="#687781")
        for spine in ax.spines.values():
            spine.set_color("#77828a")
            spine.set_linewidth(.65)
    fig.savefig(tep, bbox_inches='tight', pad_inches=.08, dpi=320)
