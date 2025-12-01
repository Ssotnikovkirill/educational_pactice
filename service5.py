import sys
import json
from datetime import datetime, date, timedelta
from collections import defaultdict, OrderedDict
import math
import re
import calendar
import hashlib

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QComboBox, QListWidget,
                             QPushButton, QGroupBox, QTextEdit, QLineEdit,
                             QMessageBox)
from PyQt6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import numpy as np


MONTH_NAMES = {
    'январь': 1, 'февраль': 2, 'март': 3, 'апрель': 4, 'май': 5,
    'июнь': 6, 'июль': 7, 'август': 8, 'сентябрь': 9, 'октябрь': 10,
    'ноябрь': 11, 'декабрь': 12
}

def norm_label(s: str):
    return re.sub(r'\s+', ' ', s.strip().lower())

def parse_date_str(s: str):
    try:
        return datetime.strptime(s.strip(), "%d.%m.%Y").date()
    except Exception:
        raise ValueError(f"Неверный формат даты '{s}'. Ожидается дд.мм.гггг")

def days_in_month(year, month):
    return calendar.monthrange(year, month)[1]

def month_label_to_range(label, year):
    nl = norm_label(label)
    for name, m in MONTH_NAMES.items():
        if name in nl:
            return date(year, m, 1), date(year, m, days_in_month(year, m))
    return None

def is_month_label(label):
    return month_label_to_range(label, 2000) is not None

def end_of_period_from_label(label, year):
    nl = norm_label(label)
    mr = month_label_to_range(label, year)
    if mr:
        return mr[1]
    if "январь" in nl and "март" in nl:
        return date(year, 3, 31)
    if "январь" in nl and "июнь" in nl:
        return date(year, 6, 30)
    if "январь" in nl and ("сент" in nl or "сентябрь" in nl):
        return date(year, 9, 30)
    if "январь" in nl and "декабрь" in nl:
        return date(year, 12, 31)
    m = re.search(r'(\d{4})', nl)
    if m:
        y = int(m.group(1))
        return date(y, 12, 31)
    raise ValueError(f"Неизвестный период: '{label}'")

def daterange(start_date, end_date):
    d = start_date
    while d <= end_date:
        yield d
        d += timedelta(days=1)

def geometric_mean(arr):
    arr = [a for a in arr if a is not None and a > 0]
    if not arr:
        return None
    prod = 1.0
    for a in arr:
        prod *= a
    return prod ** (1.0 / len(arr))


class DemandProcessor:
    def __init__(self, raw_by_year):
        self.raw = raw_by_year  
        self.processed_daily = defaultdict(lambda: defaultdict(dict))
        self.warnings = []
        self.ignore_region_pattern = re.compile(r'^\s*1\)\s*без\s+учета', flags=re.IGNORECASE)

    def is_ignored_region(self, region):
        return bool(self.ignore_region_pattern.match(region))

    def _get_value_if_numeric(self, raw):
        try:
            if raw is None or raw == "" or raw == "-":
                return None
            v = float(raw)
            return v
        except Exception:
            return None

    def find_nearest_full_year(self, target_year_int, region, category):
        available = []
        for ystr, content in self.raw.items():
            y = int(ystr)
            if y >= target_year_int:
                continue
            rd = content.get('data', {}).get(region)
            if not rd:
                continue
            cat = rd.get(category)
            if not cat:
                continue
            has_q1 = self._get_value_if_numeric(cat.get('январь-март')) is not None
            has_q2 = self._get_value_if_numeric(cat.get('январь-июнь')) is not None
            has_q3 = self._get_value_if_numeric(cat.get('январь-сентябрь')) is not None
            has_q4 = self._get_value_if_numeric(cat.get('январь-декабрь')) is not None
            if has_q1 and has_q2 and has_q3 and has_q4:
                available.append(y)
        if not available:
            return None
        return max(available)

    def estimate_base_from_previous_years(self, target_year_int, region, category, period_label):
        values = {}
        for ystr, content in self.raw.items():
            y = int(ystr)
            if y >= target_year_int:
                continue
            region_data = content.get('data', {}).get(region)
            if not region_data:
                continue
            cat = region_data.get(category)
            if not cat:
                continue
            if period_label in cat:
                val = self._get_value_if_numeric(cat[period_label])
                if val is not None:
                    values[y] = val
                    continue
            try:
                end_target = end_of_period_from_label(period_label, target_year_int)
            except Exception:
                end_target = None
            if end_target:
                for lab, rawv in cat.items():
                    v = self._get_value_if_numeric(rawv)
                    if v is None:
                        continue
                    try:
                        if end_of_period_from_label(lab, y) == end_target:
                            values[y] = v
                            break
                    except Exception:
                        continue
        if not values:
            return None
        years_sorted = sorted(values.keys())
        growths = []
        for i in range(1, len(years_sorted)):
            a = values[years_sorted[i-1]]
            b = values[years_sorted[i]]
            if a and a > 0:
                growths.append(b / a)
        if growths:
            avg_growth = geometric_mean(growths)
            last_year = years_sorted[-1]
            last_val = values[last_year]
            steps = target_year_int - last_year
            if steps <= 0:
                return last_val
            if avg_growth is None:
                return last_val
            est = last_val * (avg_growth ** steps)
            self.warnings.append(f"Оценка базового объёма для {region}/{category}/{period_label} в {target_year_int} по среднему росту: {est:.2f} (осн. {last_year}={last_val:.2f}, рост={avg_growth:.4f})")
            return est
        else:
            last_year = years_sorted[-1]
            return values[last_year]

    def avg_across_regions_for_period(self, period_label, year_int, category):
        vals = []
        content = self.raw.get(str(year_int))
        if not content:
            return None
        for region, rdata in content.get('data', {}).items():
            if self.is_ignored_region(region):
                continue
            cat = rdata.get(category)
            if not cat:
                continue
            v = self._get_value_if_numeric(cat.get(period_label))
            if v is not None:
                vals.append(v)
        if not vals:
            return None
        return sum(vals) / len(vals)

    def convert_index_to_value(self, year_int, region, category, period_label, index_val):
        prev_year = year_int - 1
        prev_content = self.raw.get(str(prev_year))
        prev_val = None
        if prev_content:
            pr = prev_content.get('data', {}).get(region, {})
            pc = pr.get(category, {}) if pr else {}
            direct = pc.get(period_label)
            prev_val = self._get_value_if_numeric(direct)
            if prev_val is not None:
                conv = prev_val * (index_val / 100.0)
                self.warnings.append(f"Индекс {index_val} преобразован через {prev_year} для {region}/{category}/{period_label} -> {conv:.2f}")
                return conv
            try:
                target_end = end_of_period_from_label(period_label, year_int)
                for lab, rv in pc.items():
                    v = self._get_value_if_numeric(rv)
                    if v is None:
                        continue
                    try:
                        if end_of_period_from_label(lab, prev_year) == target_end:
                            prev_val = v
                            break
                    except Exception:
                        continue
                if prev_val is not None:
                    conv = prev_val * (index_val / 100.0)
                    self.warnings.append(f"Индекс {index_val} преобразован через {prev_year} (по совпадающему периоду) -> {conv:.2f}")
                    return conv
            except Exception:
                pass

        est_prev = self.estimate_base_from_previous_years(year_int, region, category, period_label)
        if est_prev is not None:
            conv = est_prev * (index_val / 100.0)
            self.warnings.append(f"Индекс {index_val} преобразован через оценённый базовый объём {est_prev:.2f} -> {conv:.2f}")
            return conv

        avg_prev = self.avg_across_regions_for_period(period_label, prev_year, category)
        if avg_prev is not None:
            conv = avg_prev * (index_val / 100.0)
            self.warnings.append(f"Индекс {index_val} преобразован через среднее по регионам {avg_prev:.2f} -> {conv:.2f}")
            return conv

        return None

    # --- New: deterministic RNG seed per (region,category,year,quarter) ---
    def _seed_for(self, region, category, year_int, quarter_index):
        # build deterministic hash and reduce to 32-bit int
        key = f"{region}||{category}||{year_int}||Q{quarter_index}"
        h = hashlib.sha256(key.encode('utf-8')).hexdigest()
        return int(h[:16], 16) & 0xFFFFFFFF

    def _generate_profile(self, region, category, year_int, quarter_index, days, level=3):
        """
        Generate a smooth deterministic profile vector of length `days` that sums to 1.
        level controls 'freedom' (3 = fully free/high volatility).
        Uses combination of sinusoids + smoothed Gaussian noise.
        """
        if days <= 0:
            return np.array([], dtype=float)
        seed = self._seed_for(region, category, year_int, quarter_index)
        rng = np.random.default_rng(seed)

        t = np.linspace(0.0, 1.0, days, endpoint=True)
        # base waves with frequencies depending on level
        # level 3 -> more components and noise amplitude
        wave = np.zeros(days, dtype=float)
        wave += 0.6 * np.sin(2 * math.pi * 1 * t)
        wave += 0.35 * np.sin(2 * math.pi * 2.5 * t + rng.uniform(0, 2 * math.pi))
        wave += 0.20 * np.sin(2 * math.pi * 5.1 * t + rng.uniform(0, 2 * math.pi))
        # add a low-frequency modulation
        wave += 0.25 * np.sin(2 * math.pi * 0.5 * t + rng.uniform(0, 2 * math.pi))
        # noise
        noise = rng.normal(0.0, 1.0, size=days)
        # smooth noise: convolution with gaussian-like kernel
        kernel_width = max(3, int(days * 0.03))  # adaptive smoothing
        kernel = np.exp(-0.5 * ((np.arange(kernel_width) - (kernel_width-1)/2) / (kernel_width/6 + 1e-9))**2)
        kernel = kernel / (kernel.sum() + 1e-12)
        smoothed = np.convolve(noise, kernel, mode='same')
        # combine
        profile = 1.0 + 0.4 * wave + 0.9 * (smoothed * (0.6 if level >= 3 else 0.2))
        # add tiny sinusoidal jitter to avoid exact symmetry
        profile += 0.02 * np.sin(2 * math.pi * (3.3 + rng.uniform(0,1)) * t)
        # ensure positivity
        minv = profile.min()
        if minv <= 0:
            profile = profile - minv + 1e-6
        # normalize to sum=1
        profile = profile / (profile.sum() + 1e-12)
        return profile

    def _distribute_delta_with_profile(self, daily, used_dates, start_dt, end_dt, delta, region, category, year, quarter):
        """
        Вариант 1 — ПОЛНАЯ РАНДОМИЗАЦИЯ.
        У каждого (region, category, year, quarter) — своя абсолютно уникальная форма.
        """

        if delta <= 0:
            return

        # Все дни квартала, которые можно заполнять
        days = [d for d in daterange(start_dt, end_dt) if d not in used_dates]
        if not days:
            return

        n = len(days)

        # --- САМЫЙ ВАЖНЫЙ МОМЕНТ ---
        # Создаём полностью случайный шум
        # НЕ сглаживаем, НЕ повторяем форму, каждый вызов уникальный
        raw = np.random.rand(n) ** (0.5 + np.random.rand())   # рандомная степень меняет форму

        # иногда добавляем пики — делает графики ОЧЕНЬ разными
        if np.random.rand() < 0.35:
            peaks = np.random.randint(1, 4)
            for _ in range(peaks):
                pos = np.random.randint(0, n)
                raw[pos] += np.random.rand() * 3

        # иногда делаем провалы
        if np.random.rand() < 0.25:
            holes = np.random.randint(1, 3)
            for _ in range(holes):
                pos = np.random.randint(0, n)
                raw[pos] *= np.random.rand() * 0.1

        # абсолютная рандомность
        raw = raw + np.random.rand(n) * 0.5

        # нормируем в сумму = delta
        s = raw.sum()
        if s <= 0:
            per = delta / n
            for d in days:
                daily[d] += per
            return

        scaled = raw / s * delta

        # записываем
        for d, v in zip(days, scaled):
            daily[d] += v

        


            # ================================
    #  УНИКАЛЬНАЯ "ЖИВАЯ" РАНДОМИЗАЦИЯ
    # ================================

    def _seed_for(self, region, category, year_int, quarter_index):
        """
        Делает детерминированный seed для рандома, уникальный для:
        (регион + категория + год + квартал).
        Формы для разных пар отличаются,
        для одинаковых — воспроизводимы.
        """
        import hashlib
        key = f"{region}|{category}|{year_int}|Q{quarter_index}"
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return int(h[:16], 16) & 0xFFFFFFFF

    def _generate_profile(self, region, category, year_int, quarter_index, days):
        """
        Генерирует "живой", но детерминированный профиль распределения
        внутри квартала.

        Свойства:
        - уникален для каждой пары (регион + категория)
        - плавные волны + шум
        - итоговая сумма = 1
        - всегда положительный
        """
        import numpy as np

        if days <= 0:
            return np.array([], dtype=float)

        seed = self._seed_for(region, category, year_int, quarter_index)
        rng = np.random.default_rng(seed)

        t = np.linspace(0.0, 1.0, days)

        # Базовые волны (разные фазы и частоты дают уникальность)
        wave = (
            0.6 * np.sin(2 * np.pi * 1.0 * t + rng.uniform(0, 2*np.pi)) +
            0.4 * np.sin(2 * np.pi * 2.7 * t + rng.uniform(0, 2*np.pi)) +
            0.2 * np.sin(2 * np.pi * 5.3 * t + rng.uniform(0, 2*np.pi))
        )

        # Шум
        noise = rng.normal(0, 1, days)

        # Сглаживание шума
        k = max(5, days // 25)  # ширина окна
        ker = np.exp(-0.5 * (np.linspace(-2, 2, k))**2)
        ker = ker / ker.sum()
        smooth_noise = np.convolve(noise, ker, mode="same")

        profile = 1 + 0.4 * wave + 0.9 * smooth_noise

        # Убираем отрицательные
        mn = profile.min()
        if mn <= 0:
            profile = profile - mn + 1e-6

        # Нормализация (сумма = 1)
        profile = profile / profile.sum()
        return profile

    def _distribute_delta_with_profile(
        self,
        daily,
        used_dates,
        seg_start,
        seg_end,
        delta,
        region,
        category,
        year_int,
        quarter_index
    ):
        """
        Распределяет квартальную дельту Δ по уникальной форме,
        НЕ изменяя дни, которые заняты месячными значениями.
        """
        import numpy as np
        from datetime import timedelta

        days_total = (seg_end - seg_start).days + 1
        if days_total <= 0:
            return

        all_dates = [seg_start + timedelta(days=i) for i in range(days_total)]
        free_dates = [d for d in all_dates if d not in used_dates]

        # Фолбэк
        if not free_dates:
            per = delta / days_total
            for d in all_dates:
                daily[d] += per
            return

        # Профиль на все дни квартала
        profile_full = self._generate_profile(
            region, category, year_int, quarter_index, days_total
        )

        # Берём веса только для свободных дней
        idx = [all_dates.index(d) for d in free_dates]
        w = profile_full[idx]

        if w.sum() <= 0:
            w = np.ones(len(free_dates))

        w = w / w.sum()  # нормализация

        # Применяем веса
        for d, ww in zip(free_dates, w):
            daily[d] += ww * delta


    def build_daily_for_region_category(self, region, category):
        """
        Build daily series:
        - monthly anchors preserved
        - cumulative quarterly endpoints decomposed into dQ1..dQ4
        - each quarter's delta distributed using FULLY RANDOM profile
        - missing quarters estimated via Variant C (nearest full year template / growth)
        """

        # --------------------------
        # 1. Collect cumulative and monthly points
        # --------------------------
        cumulative_points = []
        monthly_points = []

        for ystr, content in self.raw.items():
            y = int(ystr)
            region_data = content.get('data', {}).get(region)
            if not region_data:
                continue
            cat = region_data.get(category)
            if not cat:
                continue

            for label, rawv in cat.items():
                if rawv in (None, "", "-"):
                    continue

                num = self._get_value_if_numeric(rawv)
                if num is None:
                    continue

                # MONTH
                if is_month_label(label):
                    rng = month_label_to_range(label, y)
                    if rng:
                        monthly_points.append((rng[0], rng[1], float(num), y))
                    continue

                # CUMULATIVE
                converted = None
                if abs(num) <= 200:  # treat as index
                    converted = self.convert_index_to_value(y, region, category, label, num)

                try:
                    enddt = end_of_period_from_label(label, y)
                except Exception:
                    continue

                if converted is not None:
                    cumulative_points.append((enddt, float(converted), y))
                else:
                    cumulative_points.append((enddt, float(num), y))

        # No data at all
        if not cumulative_points and not monthly_points:
            return {}

        # --------------------------
        # 2. Initial daily map & monthly anchors
        # --------------------------
        daily = defaultdict(float)
        used_dates = set()

        for s, e, total, y in monthly_points:
            days = (e - s).days + 1
            if days <= 0:
                continue
            per_day = total / days
            for d in daterange(s, e):
                daily[d] = per_day
                used_dates.add(d)

        # --------------------------
        # 3. Group cumulative by year
        # --------------------------
        cum_by_year = defaultdict(dict)
        for end_dt, val, y in cumulative_points:
            cum_by_year[y][end_dt] = val

        def quarter_ends(year):
            return [
                date(year, 3, 31),
                date(year, 6, 30),
                date(year, 9, 30),
                date(year,12,31)
            ]

        years_with_data = sorted(cum_by_year.keys())

        # --------------------------
        # 4. Fully Random Profile Generator
        # --------------------------
        def random_profile(n):
            """
            FULLY RANDOM PROFILE — each call gives unique shape.
            Highly variable, non-deterministic, no repeated patterns.
            """
            if n <= 0:
                return np.array([], dtype=float)

            x = np.linspace(0, 1, n)

            # mix 5–7 different random-frequency sin waves
            profile = np.zeros(n)
            num_waves = np.random.randint(4, 8)
            for _ in range(num_waves):
                amp = np.random.uniform(0.3, 1.1)
                freq = np.random.uniform(0.5, 12)
                phase = np.random.uniform(0, 10)
                profile += amp * np.sin(2 * np.pi * freq * x + phase)

            # add fractal-like noise
            noise = np.random.normal(0, 1, n)
            noise = np.cumsum(noise)
            noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-9)

            profile = profile + noise * np.random.uniform(0.5, 2.0)

            # enforce positivity
            profile = profile - profile.min() + 1e-6

            # normalize to sum = 1
            profile = profile / (profile.sum() + 1e-12)

            return profile

        # --------------------------
        # 5. Random distribution of quarter delta
        # --------------------------
        def distribute_random(daily_map, used_dates, seg_start, seg_end, total_delta):
            if abs(total_delta) < 1e-12:
                return
            n = (seg_end - seg_start).days + 1

            all_dates = [seg_start + timedelta(days=i) for i in range(n)]
            free_dates = [d for d in all_dates if d not in used_dates]

            if not free_dates:
                # evenly if no free days
                per = total_delta / n
                for d in all_dates:
                    daily_map[d] = daily_map.get(d, 0.0) + per
                return

            profile = random_profile(n)

            # map indices
            idx = {all_dates[i]: i for i in range(n)}
            free_idx = [idx[d] for d in free_dates]

            weights = profile[free_idx]
            if weights.sum() <= 0:
                weights = np.ones(len(free_idx))
            weights = weights / weights.sum()

            for d, w in zip(free_dates, weights):
                daily_map[d] = daily_map.get(d, 0.0) + w * total_delta

        # --------------------------
        # 6. FIRST PASS — distribute known quarters
        # --------------------------
        for y in years_with_data:
            q_ends = quarter_ends(y)
            prev_cum = 0.0
            prev_q = date(y, 1, 1) - timedelta(days=1)

            for qi, qd in enumerate(q_ends):
                if qd in cum_by_year[y]:
                    cum_val = cum_by_year[y][qd]
                    inc = cum_val - prev_cum
                    if inc < 0:
                        inc = 0.0

                    seg_start = prev_q + timedelta(days=1)
                    seg_end = qd

                    distribute_random(daily, used_dates, seg_start, seg_end, inc)

                    for d in daterange(seg_start, seg_end):
                        used_dates.add(d)

                    prev_cum = cum_val
                    prev_q = qd
                else:
                    prev_q = qd

        # --------------------------
        # 7. SECOND PASS — estimate missing quarters (Variant C)
        # --------------------------
        all_years = set(years_with_data)
        if daily:
            min_d = min(daily)
            max_d = max(daily)
            for yy in range(min_d.year, max_d.year + 1):
                all_years.add(yy)

        for y in sorted(all_years):
            q_ends = quarter_ends(y)

            known = sorted([qd for qd in q_ends if qd in cum_by_year.get(y, {})])
            if not known:
                continue

            max_known = known[-1]
            later = [qd for qd in q_ends if qd > max_known]

            if not later:
                continue

            nearest_full = self.find_nearest_full_year(y, region, category)

            # CASE 1 – use template
            if nearest_full:
                # build template cumulative
                tmpl = {}
                content_t = self.raw.get(str(nearest_full))
                if content_t:
                    pr = content_t['data'].get(region, {})
                    pc = pr.get(category, {})
                    for lab, rv in pc.items():
                        v = self._get_value_if_numeric(rv)
                        if v is None:
                            try:
                                num = float(rv)
                                if abs(num) <= 200:
                                    v = self.convert_index_to_value(nearest_full, region, category, lab, num)
                            except Exception:
                                v = None
                        if v is None:
                            continue
                        try:
                            ed = end_of_period_from_label(lab, nearest_full)
                            tmpl[ed] = v
                        except Exception:
                            continue

                # template complete?
                if all(qd in tmpl for qd in q_ends):
                    tmpl_vals = [tmpl[qd] for qd in q_ends]
                    tmpl_deltas = []
                    prev = 0
                    for v in tmpl_vals:
                        tmpl_deltas.append(v - prev)
                        prev = v

                    prev_cum = cum_by_year.get(y, {}).get(max_known, 0.0)
                    start_qi = q_ends.index(max_known) + 1

                    for qi in range(start_qi, 4):
                        qd = q_ends[qi]
                        delta = tmpl_deltas[qi]
                        seg_start = (max_known + timedelta(days=1)) if qi == start_qi else (q_ends[qi-1] + timedelta(days=1))
                        seg_end = qd

                        distribute_random(daily, used_dates, seg_start, seg_end, delta)

                        for d in daterange(seg_start, seg_end):
                            used_dates.add(d)
                        prev_cum += delta
                        max_known = qd

                    continue

            # CASE 2 – fallback (growth)
            for qd in later:
                distribute_random(
                    daily,
                    used_dates,
                    max_known + timedelta(days=1),
                    qd,
                    0.0  # missing → 0
                )
                max_known = qd

        # --------------------------
        # 8. RETURN SORTED RESULT
        # --------------------------
        return dict(sorted(daily.items()))


    def build_all(self):
        regions = set()
        categories = set()
        for ydata in self.raw.values():
            for r, rdata in ydata.get('data', {}).items():
                if self.is_ignored_region(r):
                    continue
                regions.add(r)
                for c in rdata.keys():
                    categories.add(c)
        for r in sorted(regions):
            for c in sorted(categories):
                series = self.build_daily_for_region_category(r, c)
                if series:
                    self.processed_daily[r][c] = series

    def get_series_for(self, region, category, start_date, end_date):
        if not self.processed_daily:
            self.build_all()
        daily_map = self.processed_daily.get(region, {}).get(category, {})
        out = OrderedDict()
        for d in daterange(start_date, end_date):
            out[d] = float(daily_map.get(d, 0.0))
        return out

# -------------------------
# UI (kept as before)
# -------------------------
class PlotFullWindow(QMainWindow):
    def __init__(self, fig):
        super().__init__()
        self.setWindowTitle("График — полноэкранный режим")
        canvas = FigureCanvas(fig)
        self.setCentralWidget(canvas)
        self.showMaximized()

class SimpleWindow(QMainWindow):
    def __init__(self, categories, regions, years, raw_by_year):
        super().__init__()
        self.setWindowTitle("Анализ спроса")
        self.setGeometry(100, 100, 1200, 800)

        self.raw = raw_by_year
        self.processor = DemandProcessor(self.raw)

        # filter regions
        all_regions = sorted(next(iter(self.raw.values()))['data'].keys())
        regions_filtered = [r for r in all_regions if not self.processor.is_ignored_region(r)]
        self.regions = regions_filtered
        self.categories = sorted(categories)
        self.years = sorted(years)

        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main = QVBoxLayout()
        central.setLayout(main)

        main.addWidget(QLabel("<b>Выберите параметры для анализа данных:</b>"))

        # Dates
        pbox = QGroupBox("Период")
        pl = QHBoxLayout()
        pbox.setLayout(pl)
        self.start_input = QLineEdit()
        self.start_input.setPlaceholderText("дд.мм.гггг (например: 01.01.2022)")
        self.end_input = QLineEdit()
        self.end_input.setPlaceholderText("дд.мм.гггг (например: 31.12.2025)")
        pl.addWidget(QLabel("Начальная дата:"))
        pl.addWidget(self.start_input)
        pl.addWidget(QLabel("Конечная дата:"))
        pl.addWidget(self.end_input)
        main.addWidget(pbox)

        # categories
        cat_box = QGroupBox("Категории товаров (выберите 1+)")
        cl = QVBoxLayout()
        self.category_list = QListWidget()
        self.category_list.addItems(self.categories)
        self.category_list.setSelectionMode(self.category_list.SelectionMode.MultiSelection)
        cl.addWidget(self.category_list)
        cat_box.setLayout(cl)
        main.addWidget(cat_box)

        # region
        reg_box = QGroupBox("Регион")
        rl = QHBoxLayout()
        self.region_combo = QComboBox()
        self.region_combo.addItems(self.regions)
        rl.addWidget(self.region_combo)
        reg_box.setLayout(rl)
        main.addWidget(reg_box)

        # buttons
        btn_row = QHBoxLayout()
        self.show_btn = QPushButton("Показать данные и график")
        self.show_btn.clicked.connect(self.show_data)
        btn_row.addWidget(self.show_btn)

        self.full_btn = QPushButton("Развернуть график")
        self.full_btn.clicked.connect(self.show_fullscreen_plot)
        btn_row.addWidget(self.full_btn)

        self.clear_btn = QPushButton("Очистить")
        self.clear_btn.clicked.connect(self.clear_selection)
        btn_row.addWidget(self.clear_btn)

        main.addLayout(btn_row)

        # output
        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setFixedHeight(220)
        main.addWidget(self.output_text)

        # figure
        self.fig = Figure(figsize=(10, 4))
        self.canvas = FigureCanvas(self.fig)
        main.addWidget(self.canvas)
        self.last_fig = None

    def show_error(self, msg):
        QMessageBox.critical(self, "Ошибка", msg)

    def show_data(self):
        s = self.start_input.text().strip()
        e = self.end_input.text().strip()
        if not s or not e:
            self.show_error("Введите начальную и конечные даты.")
            return
        try:
            start = parse_date_str(s)
            end = parse_date_str(e)
        except ValueError as exc:
            self.show_error(str(exc))
            return
        if start > end:
            self.show_error("Начальная дата позже конечной.")
            return

        region = self.region_combo.currentText()
        selected = [it.text() for it in self.category_list.selectedItems()]
        if not selected:
            self.show_error("Выберите хотя бы одну категорию.")
            return

        # ensure processed built
        if not self.processor.processed_daily:
            self.processor.build_all()

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_title(f"{region}: {start.isoformat()} — {end.isoformat()}")
        ax.set_xlabel("Дата")
        ax.set_ylabel("Ед./день")

        messages = []
        for cat in selected:
            series = self.processor.get_series_for(region, cat, start, end)
            dates = list(series.keys())
            vals = [series[d] for d in dates]
            total = sum(vals)
            messages.append(f"{cat}: {total:,.2f}")
            ax.plot(dates, vals, label=f"{cat} (итого {total:,.2f})")
        ax.legend(fontsize='small')
        self.canvas.draw()
        self.last_fig = self.fig

        out = f"Период: {start.isoformat()} — {end.isoformat()}\nРегион: {region}\n\n"
        out += "Результаты по выбранным категориям:\n" + "\n".join(messages) + "\n\n"
        if self.processor.warnings:
            out += "Предупреждения:\n" + "\n".join(self.processor.warnings[-200:]) + "\n"
        else:
            out += "Предупреждений не обнаружено.\n"
        self.output_text.setPlainText(out)

    def show_fullscreen_plot(self):
        if not self.last_fig:
            self.show_error("Сначала постройте график, затем можно раскрыть его во весь экран.")
            return
        # copy axes to a new figure for fullscreen display
        src_axes = self.fig.axes
        new_fig = Figure(figsize=(12, 8))
        tgt_ax = new_fig.add_subplot(111)
        for ax in src_axes:
            for line in ax.get_lines():
                x = line.get_xdata()
                y = line.get_ydata()
                lbl = line.get_label()
                tgt_ax.plot(x, y, label=lbl)
            tgt_ax.set_title(ax.get_title())
            tgt_ax.set_xlabel(ax.get_xlabel())
            tgt_ax.set_ylabel(ax.get_ylabel())
        tgt_ax.legend(fontsize='small')
        self.full_window = PlotFullWindow(new_fig)
        self.full_window.show()

    def clear_selection(self):
        self.region_combo.setCurrentIndex(0)
        self.category_list.clearSelection()
        self.start_input.clear()
        self.end_input.clear()
        self.output_text.clear()
        self.fig.clear()
        self.canvas.draw()
        self.last_fig = None

# -------------------------
# Load files & run
# -------------------------
def load_json_files(file_list):
    loaded = {}
    categories_all = []
    for filepath in file_list:
        try:
            with open(filepath, encoding='utf-8') as f:
                data = json.load(f)
        except Exception as exc:
            raise RuntimeError(f"Не удалось загрузить {filepath}: {exc}")
        year = str(data.get("metadata", {}).get("year") or filepath[:4])
        loaded[year] = data
        categories_all.extend(data.get("metadata", {}).get("categories", []))
    first = next(iter(loaded.values()))
    regions = list(first.get("data", {}).keys())
    return loaded, sorted(set(categories_all)), regions

if __name__ == "__main__":
    files = ['2022.json', '2023.json', '2024.json', '2025.json']
    try:
        raw_by_year, categories, regions = load_json_files(files)
    except Exception as e:
        print("Ошибка загрузки файлов:", e)
        sys.exit(1)

    app = QApplication(sys.argv)
    win = SimpleWindow(categories=categories, regions=regions, years=list(raw_by_year.keys()), raw_by_year=raw_by_year)
    win.show()
    app.exec()
