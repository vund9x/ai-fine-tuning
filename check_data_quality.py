"""
Kiểm tra chất lượng dữ liệu training (sau refactor sang chat template)
"""
from __future__ import annotations

from typing import List

from fine_tuning.data_utils import load_all_data
from fine_tuning.logging_utils import get_logger, log_section

logger = get_logger("check_data")


def _stats(name: str, arr: List[int]) -> None:
    if not arr:
        return
    logger.info("📏 %s: avg=%.1f từ, min=%d, max=%d", name, sum(arr) / len(arr), min(arr), max(arr))


def analyze_data_quality() -> None:
    log_section(logger, "📊 PHÂN TÍCH CHẤT LƯỢNG DỮ LIỆU")

    try:
        data = load_all_data()
    except Exception as e:
        logger.error("❌ Lỗi load dữ liệu: %s", e)
        return

    if not data:
        logger.error("❌ Không có dữ liệu!")
        return

    logger.info("📈 Tổng số samples: %d", len(data))

    user_lens: List[int] = []
    asst_lens: List[int] = []
    empty_count = short_count = long_count = 0

    for item in data:
        u = (item.get('user') or '').split()
        a = (item.get('assistant') or '').split()
        user_lens.append(len(u))
        asst_lens.append(len(a))

        total = len(u) + len(a)
        if total == 0:
            empty_count += 1
        elif total < 5:
            short_count += 1
        elif total > 1000:
            long_count += 1

    _stats("User", user_lens)
    _stats("Assistant", asst_lens)

    if empty_count:
        logger.warning("⚠️ Samples trống: %d", empty_count)
    if short_count:
        logger.warning("⚠️ Samples quá ngắn (<5 từ tổng): %d", short_count)
    if long_count:
        logger.warning("⚠️ Samples quá dài (>1000 từ tổng): %d", long_count)

    logger.info("💡 Đề xuất:")
    if empty_count > 0 or short_count > 0:
        logger.info("   - Loại bỏ samples trống/quá ngắn")
    if long_count > len(data) * 0.1:
        logger.info("   - Cân nhắc giảm MAX_LENGTH hoặc chia nhỏ samples dài")
    if len(data) < 100:
        logger.info("   - Cần thêm dữ liệu (khuyến nghị >500 samples)")

    logger.info("✅ Phân tích hoàn thành!")


if __name__ == "__main__":
    analyze_data_quality()
