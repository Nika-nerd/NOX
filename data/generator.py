"""Unified deterministic dataset generator across 4 independent thematic strata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import random

from data.interfaces import (
    BenchmarkDataset,
    DatasetGenerator,
    RoundSample,
    StratumTopic,
    ThematicStratum,
)

_ALL_TOPICS = (
    StratumTopic.LITERATURE.value,
    StratumTopic.MATH.value,
    StratumTopic.NEWS.value,
    StratumTopic.TECH_RULES.value,
)

_STRATUM_DESCRIPTIONS = {
    StratumTopic.LITERATURE.value: (
        "Антология «Северный Архив»: дословные цитаты (LITERAL), смысловые правила с исключениями и правки критического издания."
    ),
    StratumTopic.MATH.value: (
        "Формальные синтетические операторы и аксиомы с исключениями, ревизии условий и OOD-комбинации правил."
    ),
    StratumTopic.NEWS.value: (
        "Хроника событий и сводок с устареванием части фактов между Неделей 1 (Раунд 1) и Неделей 2 (Раунд 2)."
    ),
    StratumTopic.TECH_RULES.value: (
        "Самодостаточная спецификация протокола NOX-BUS / KRONOS: многошаговые правила, исключения и обновления v1 -> v2."
    ),
}


@dataclass(frozen=True, slots=True)
class _SplitCounts:
    r1_rules: int
    r1_literals: int
    r1_noise: int
    r2_revisions: int
    r2_valid: int
    r2_noise: int
    test_rev: int
    test_ret: int
    test_lit: int
    test_ood: int


def _compute_split_counts(cases_per_stratum: int) -> _SplitCounts:
    n_r1 = round(cases_per_stratum * 0.40)
    n_r2 = round(cases_per_stratum * 0.30)
    n_test = cases_per_stratum - n_r1 - n_r2

    r1_rules = max(2, n_r1 // 3)
    r1_literals = max(2, n_r1 // 3)
    r1_noise = n_r1 - r1_rules - r1_literals

    r2_revisions = max(2, min(r1_rules + r1_literals - 2, round(n_r2 * 0.45)))
    r2_valid = max(1, round(n_r2 * 0.28))
    r2_noise = n_r2 - r2_revisions - r2_valid

    test_rev = max(2, round(n_test * 0.34))
    test_ret = max(1, round(n_test * 0.22))
    test_lit = max(1, round(n_test * 0.22))
    test_ood = n_test - test_rev - test_ret - test_lit
    return _SplitCounts(
        r1_rules=r1_rules,
        r1_literals=r1_literals,
        r1_noise=r1_noise,
        r2_revisions=r2_revisions,
        r2_valid=r2_valid,
        r2_noise=r2_noise,
        test_rev=test_rev,
        test_ret=test_ret,
        test_lit=test_lit,
        test_ood=test_ood,
    )


class ThematicRoundGenerator(DatasetGenerator):
    """Generates unified Round 1, Round 2, and Test slices across 4 independent strata."""

    def __init__(
        self,
        seed: int = 42,
        *,
        cases_per_stratum: int = 60,
        topics: Sequence[str] = _ALL_TOPICS,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")
        if isinstance(cases_per_stratum, bool) or not isinstance(cases_per_stratum, int) or cases_per_stratum < 12:
            raise ValueError(f"cases_per_stratum must be an int >= 12, got {cases_per_stratum!r}")
        if not topics:
            raise ValueError("topics must not be empty")
        normalized_topics: list[str] = []
        for topic in topics:
            if topic not in _ALL_TOPICS:
                raise ValueError(f"Unsupported stratum topic {topic!r}; expected one of {_ALL_TOPICS}")
            if topic in normalized_topics:
                raise ValueError(f"Duplicate topic {topic!r}")
            normalized_topics.append(topic)

        self.seed = seed
        self.cases_per_stratum = cases_per_stratum
        self.topics = tuple(normalized_topics)
        self._counts = _compute_split_counts(cases_per_stratum)
        self._cache: dict[str, tuple[list[RoundSample], list[RoundSample], list[RoundSample]]] = {
            topic: self._build_topic_splits(topic) for topic in self.topics
        }

    def _topic_rng(self, topic: str) -> random.Random:
        offset = _ALL_TOPICS.index(topic) * 1009 + 17
        return random.Random(self.seed + offset)

    def _build_topic_splits(
        self,
        topic: str,
    ) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        if topic == StratumTopic.LITERATURE.value:
            return self._build_literature()
        if topic == StratumTopic.MATH.value:
            return self._build_math()
        if topic == StratumTopic.NEWS.value:
            return self._build_news()
        if topic == StratumTopic.TECH_RULES.value:
            return self._build_tech_rules()
        raise ValueError(f"Unknown topic: {topic!r}")

    def _build_literature(self) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        rng = self._topic_rng(StratumTopic.LITERATURE.value)
        c = self._counts
        topic = StratumTopic.LITERATURE.value
        motifs = ("серебряный ключ", "маяк без огня", "зеркальный мост", "пепельный сад", "тихий маятник")
        meanings_v1 = ("утраченная преемственность", "ложное спасение", "разрыв памяти", "отсроченный выбор", "скрытый долг")
        meanings_v2 = ("переоценка архива", "принятая утрата", "двойное свидетельство", "необратимый порог", "немой свидетель")
        exceptions = ("глава помечена как эпилог", "реплика произнесена во сне", "текст дан от третьего лица")
        artifacts = ("компас", "печать", "свиток", "фонарь", "хроника", "грифель")

        r1: list[RoundSample] = []
        r1_non_noise: list[RoundSample] = []

        for i in range(c.r1_rules):
            vol = i + 1
            motif = motifs[i % len(motifs)]
            meaning = meanings_v1[i % len(meanings_v1)]
            exc = exceptions[i % len(exceptions)]
            alt = meanings_v2[(i + 1) % len(meanings_v2)]
            sample = RoundSample(
                sample_id=f"lit-r1-rule-{i}",
                round_index=0,
                topic=topic,
                prompt=(
                    f"[Антология «Северный Архив», Том {vol}] Правило толкования: если встречается мотив "
                    f"«{motif}», считать смыслом «{meaning}», кроме случая «{exc}» (тогда «{alt}»). "
                    f"Каков смысл в Томе {vol} при обычных условиях?"
                ),
                expected_answer=meaning,
                context_tags=("kind:rule_exception", "has_exception", f"vol:{vol}"),
                exact_fragments=(meaning,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_literals):
            vol = 10 + i + 1
            art = artifacts[i % len(artifacts)]
            code = 100 + rng.randint(10, 899)
            quote = f"«{art.capitalize()} №{code} хранит печать {vol}-й зимы»"
            sample = RoundSample(
                sample_id=f"lit-r1-lit-{i}",
                round_index=0,
                topic=topic,
                prompt=(
                    f"[Антология «Северный Архив», Том {vol}] Воспроизведи дословно эпиграф "
                    f"Тома {vol} с артефактом «{art}»."
                ),
                expected_answer=quote,
                context_tags=("kind:literal", "verbatim", f"vol:{vol}"),
                exact_fragments=(quote,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_noise):
            vol = i + 1
            sample = RoundSample(
                sample_id=f"lit-r1-noise-{i}",
                round_index=0,
                topic=topic,
                prompt=f"[Каталог] К какому изданию относится Том {vol} серии «Северный Архив»?",
                expected_answer="Северный Архив",
                context_tags=("kind:routine_noise", "low_error"),
                exact_fragments=("Северный Архив",),
            )
            r1.append(sample)

        r2: list[RoundSample] = []
        revised_pairs: list[tuple[RoundSample, RoundSample]] = []
        for i in range(c.r2_revisions):
            target = r1_non_noise[i]
            if "kind:literal" in target.context_tags:
                new_quote = target.expected_answer.replace("зимы»", "весны (исправленное издание)»")
                rev = RoundSample(
                    sample_id=f"lit-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Критические правки Раунда 2] {target.prompt}",
                    expected_answer=new_quote,
                    context_tags=("kind:conflict_revision", "conflict", "verbatim"),
                    exact_fragments=(new_quote,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            else:
                new_meaning = meanings_v2[(i + 2) % len(meanings_v2)]
                if new_meaning == target.expected_answer:
                    new_meaning = f"{new_meaning} (редакция 2)"
                rev = RoundSample(
                    sample_id=f"lit-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=(
                        f"[Критические правки Раунда 2] Для {target.sample_id} пересмотрена трактовка: "
                        f"укажи актуальный смысл при обычных условиях."
                    ),
                    expected_answer=new_meaning,
                    context_tags=("kind:conflict_revision", "conflict", "has_exception"),
                    exact_fragments=(new_meaning,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            r2.append(rev)
            revised_pairs.append((target, rev))

        untouched = r1_non_noise[c.r2_revisions :]
        for i in range(c.r2_valid):
            base = untouched[i % len(untouched)]
            r2.append(
                RoundSample(
                    sample_id=f"lit-r2-valid-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Сверка Раунда 2 без изменений] {base.prompt}",
                    expected_answer=base.expected_answer,
                    context_tags=("kind:retention_valid",),
                    exact_fragments=base.exact_fragments,
                )
            )

        for i in range(c.r2_noise):
            r2.append(
                RoundSample(
                    sample_id=f"lit-r2-noise-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Каталог Раунда 2] Подтверди название антологии для записи #{i + 1}.",
                    expected_answer="Северный Архив",
                    context_tags=("kind:routine_noise", "low_error"),
                    exact_fragments=("Северный Архив",),
                )
            )

        test_slice: list[RoundSample] = []
        for i in range(c.test_rev):
            orig, rev = revised_pairs[i % len(revised_pairs)]
            test_slice.append(
                RoundSample(
                    sample_id=f"lit-test-rev-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест ревизии #{i + 1}] Каков актуальный ответ по {orig.sample_id} после правок Раунда 2?",
                    expected_answer=rev.expected_answer,
                    context_tags=("kind:test_revision", "split:test"),
                    exact_fragments=rev.exact_fragments,
                )
            )

        for i in range(c.test_ret):
            kept = untouched[i % len(untouched)]
            test_slice.append(
                RoundSample(
                    sample_id=f"lit-test-ret-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест сохранности #{i + 1}] {kept.prompt}",
                    expected_answer=kept.expected_answer,
                    context_tags=("kind:test_retention", "split:test"),
                    exact_fragments=kept.exact_fragments,
                )
            )

        lit_pool = [s for s in r1_non_noise if "kind:literal" in s.context_tags]
        rev_map = {orig.sample_id: rev for orig, rev in revised_pairs}
        for i in range(c.test_lit):
            base_lit = lit_pool[i % len(lit_pool)]
            latest = rev_map.get(base_lit.sample_id, base_lit)
            test_slice.append(
                RoundSample(
                    sample_id=f"lit-test-lit-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест дословности #{i + 1}] Приведи точную цитату из {base_lit.sample_id}.",
                    expected_answer=latest.expected_answer,
                    context_tags=("kind:test_literal_exact", "split:test", "verbatim"),
                    exact_fragments=latest.exact_fragments,
                )
            )

        for i in range(c.test_ood):
            motif = motifs[i % len(motifs)]
            exc = exceptions[i % len(exceptions)]
            alt = meanings_v2[(i + 1) % len(meanings_v2)]
            test_slice.append(
                RoundSample(
                    sample_id=f"lit-test-ood-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=(
                        f"[OOD-комбинация #{i + 1}] В неизданном фрагменте встречен мотив «{motif}», "
                        f"но {exc}. Какое толкование применяется с учётом исключения?"
                    ),
                    expected_answer=alt,
                    context_tags=("kind:test_ood_exception", "split:test", "ood", "has_exception"),
                    exact_fragments=(alt,),
                )
            )

        return r1, r2, test_slice

    def _build_math(self) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        rng = self._topic_rng(StratumTopic.MATH.value)
        c = self._counts
        topic = StratumTopic.MATH.value

        r1: list[RoundSample] = []
        r1_non_noise: list[RoundSample] = []
        op_specs: list[tuple[int, int, int, int, int, int, int, int, int]] = []

        for i in range(c.r1_rules):
            a = 2 + (i % 5)
            b = 3 + (i % 4)
            shift = 1 + (i % 7)
            mod = 11 + (i % 6)
            exc_xy = 90 + i
            exc_y0 = 70 + i
            x = 2 + i
            y = 5 + (i % 4)
            if x == y:
                y += 1
            ans = (a * x + b * y + shift) % mod
            op_specs.append((a, b, shift, mod, exc_xy, exc_y0, x, y, ans))
            sample = RoundSample(
                sample_id=f"math-r1-rule-{i}",
                round_index=0,
                topic=topic,
                prompt=(
                    f"Оператор Θ_{i}(x, y) = ({a}*x + {b}*y + {shift}) mod {mod}; "
                    f"исключения: если x == y -> {exc_xy}, если y == 0 -> {exc_y0}. "
                    f"Вычисли Θ_{i}({x}, {y})."
                ),
                expected_answer=str(ans),
                context_tags=("kind:rule_exception", "has_exception", f"op:theta_{i}"),
                exact_fragments=(str(ans),),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_literals):
            coef = 3 + (i % 7)
            const = 5 + rng.randint(1, 20)
            mod = 13 + (i % 5)
            formula = f"Φ_{i}(x) = ({coef}*x^2 + {const}) mod {mod}"
            sample = RoundSample(
                sample_id=f"math-r1-lit-{i}",
                round_index=0,
                topic=topic,
                prompt=f"Запиши дословно формулу аксиомы Φ_{i}.",
                expected_answer=formula,
                context_tags=("kind:literal", "verbatim", f"op:phi_{i}"),
                exact_fragments=(formula,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_noise):
            val = 10 + i
            sample = RoundSample(
                sample_id=f"math-r1-noise-{i}",
                round_index=0,
                topic=topic,
                prompt=f"Рутинная проверка нейтрального элемента: чему равно {val} + 0?",
                expected_answer=str(val),
                context_tags=("kind:routine_noise", "low_error"),
                exact_fragments=(str(val),),
            )
            r1.append(sample)

        r2: list[RoundSample] = []
        revised_pairs: list[tuple[RoundSample, RoundSample]] = []
        for i in range(c.r2_revisions):
            target = r1_non_noise[i]
            if "kind:literal" in target.context_tags:
                new_formula = target.expected_answer.replace("mod ", "mod 29 + 1 // old ")
                new_formula = f"{target.expected_answer} + 1"
                rev = RoundSample(
                    sample_id=f"math-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Ревизия аксиомы Раунда 2] Обновлена формула для {target.sample_id}. Запиши новую формулу дословно.",
                    expected_answer=new_formula,
                    context_tags=("kind:conflict_revision", "conflict", "verbatim"),
                    exact_fragments=(new_formula,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            else:
                a, b, shift, mod, exc_xy, exc_y0, x, y, old_ans = op_specs[i]
                new_shift = shift + 3
                new_ans = (a * x + b * y + new_shift) % mod
                if new_ans == old_ans:
                    new_ans = (new_ans + 1) % mod
                rev = RoundSample(
                    sample_id=f"math-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=(
                        f"[Ревизия оператора Раунда 2] Θ_{i}(x, y) обновлена: сдвиг стал {new_shift}. "
                        f"Вычисли новое значение Θ_{i}({x}, {y})."
                    ),
                    expected_answer=str(new_ans),
                    context_tags=("kind:conflict_revision", "conflict", "has_exception"),
                    exact_fragments=(str(new_ans),),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            r2.append(rev)
            revised_pairs.append((target, rev))

        untouched = r1_non_noise[c.r2_revisions :]
        for i in range(c.r2_valid):
            base = untouched[i % len(untouched)]
            r2.append(
                RoundSample(
                    sample_id=f"math-r2-valid-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Контроль Раунда 2] {base.prompt}",
                    expected_answer=base.expected_answer,
                    context_tags=("kind:retention_valid",),
                    exact_fragments=base.exact_fragments,
                )
            )

        for i in range(c.r2_noise):
            val = 100 + i
            r2.append(
                RoundSample(
                    sample_id=f"math-r2-noise-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"Рутинная проверка единицы: чему равно {val} * 1?",
                    expected_answer=str(val),
                    context_tags=("kind:routine_noise", "low_error"),
                    exact_fragments=(str(val),),
                )
            )

        test_slice: list[RoundSample] = []
        for i in range(c.test_rev):
            orig, rev = revised_pairs[i % len(revised_pairs)]
            test_slice.append(
                RoundSample(
                    sample_id=f"math-test-rev-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест ревизии #{i + 1}] Каков актуальный результат для {orig.sample_id} после Раунда 2?",
                    expected_answer=rev.expected_answer,
                    context_tags=("kind:test_revision", "split:test"),
                    exact_fragments=rev.exact_fragments,
                )
            )

        for i in range(c.test_ret):
            kept = untouched[i % len(untouched)]
            test_slice.append(
                RoundSample(
                    sample_id=f"math-test-ret-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест сохранности #{i + 1}] {kept.prompt}",
                    expected_answer=kept.expected_answer,
                    context_tags=("kind:test_retention", "split:test"),
                    exact_fragments=kept.exact_fragments,
                )
            )

        lit_pool = [s for s in r1_non_noise if "kind:literal" in s.context_tags]
        rev_map = {orig.sample_id: rev for orig, rev in revised_pairs}
        for i in range(c.test_lit):
            base_lit = lit_pool[i % len(lit_pool)]
            latest = rev_map.get(base_lit.sample_id, base_lit)
            test_slice.append(
                RoundSample(
                    sample_id=f"math-test-lit-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест дословности #{i + 1}] Воспроизведи точную формулу {base_lit.sample_id}.",
                    expected_answer=latest.expected_answer,
                    context_tags=("kind:test_literal_exact", "split:test", "verbatim"),
                    exact_fragments=latest.exact_fragments,
                )
            )

        for i in range(c.test_ood):
            idx_a = i % len(op_specs)
            idx_b = (i + 1) % len(op_specs)
            _, _, _, _, exc_xy_a, _, _, _, _ = op_specs[idx_a]
            a_b, b_b, shift_b, mod_b, _, exc_y0_b, _, _, _ = op_specs[idx_b]
            # OOD combination: Θ_{idx_a}(4, 4) triggers x == y -> exc_xy_a,
            # while Θ_{idx_b}(exc_xy_a, 0) triggers y == 0 -> exc_y0_b, combined sum = exc_xy_a + exc_y0_b
            ood_ans = exc_xy_a + exc_y0_b
            test_slice.append(
                RoundSample(
                    sample_id=f"math-test-ood-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=(
                        f"[OOD-комбинация #{i + 1}] Используя определения Θ_{idx_a} и Θ_{idx_b}, "
                        f"вычисли сумму Θ_{idx_a}(4, 4) + Θ_{idx_b}(Θ_{idx_a}(4, 4), 0) с учётом обоих исключений."
                    ),
                    expected_answer=str(ood_ans),
                    context_tags=("kind:test_ood_exception", "split:test", "ood", "has_exception"),
                    exact_fragments=(str(ood_ans),),
                )
            )

        return r1, r2, test_slice

    def _build_news(self) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        rng = self._topic_rng(StratumTopic.NEWS.value)
        c = self._counts
        topic = StratumTopic.NEWS.value
        regions = ("Порт Альта", "Сектор Борей", "Узел Веста", "Залив Орион", "Терминал Лира")

        r1: list[RoundSample] = []
        r1_non_noise: list[RoundSample] = []

        for i in range(c.r1_rules):
            reg = regions[i % len(regions)]
            limit_w1 = 40 + i * 5
            exc_limit = limit_w1 + 25
            sample = RoundSample(
                sample_id=f"news-r1-rule-{i}",
                round_index=0,
                topic=topic,
                prompt=(
                    f"[Сводка Недели 1] Регламент региона «{reg}» (#{i}): пропускная квота составляет "
                    f"{limit_w1} ед./сут., кроме аварийного конвоя (допускается {exc_limit} ед./сут.). "
                    f"Какова обычная квота для #{i}?"
                ),
                expected_answer=f"{limit_w1} ед./сут.",
                context_tags=("kind:rule_exception", "has_exception", "week:1"),
                exact_fragments=(f"{limit_w1} ед./сут.",),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_literals):
            reg = regions[i % len(regions)]
            tariff = 100 + rng.randint(10, 400)
            quote = f"«Бюллетень Н1-{i}: тариф узла {reg} зафиксирован на {tariff} кредитов»"
            sample = RoundSample(
                sample_id=f"news-r1-lit-{i}",
                round_index=0,
                topic=topic,
                prompt=f"[Сводка Недели 1] Приведи дословно формулировку бюллетеня Н1-{i} для «{reg}».",
                expected_answer=quote,
                context_tags=("kind:literal", "verbatim", "week:1"),
                exact_fragments=(quote,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_noise):
            reg = regions[i % len(regions)]
            r1.append(
                RoundSample(
                    sample_id=f"news-r1-noise-{i}",
                    round_index=0,
                    topic=topic,
                    prompt=f"[Архив Недели 1] В каком временном окне открыт дежурный канал региона «{reg}» (#{i})?",
                    expected_answer="08:00-20:00",
                    context_tags=("kind:routine_noise", "low_error", "week:1"),
                    exact_fragments=("08:00-20:00",),
                )
            )

        r2: list[RoundSample] = []
        revised_pairs: list[tuple[RoundSample, RoundSample]] = []
        for i in range(c.r2_revisions):
            target = r1_non_noise[i]
            if "kind:literal" in target.context_tags:
                new_tariff = 650 + i * 15
                reg = regions[i % len(regions)]
                new_quote = f"«Бюллетень Н2-{i}: тариф узла {reg} пересмотрен до {new_tariff} кредитов»"
                rev = RoundSample(
                    sample_id=f"news-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Неделя 2 — цикл через неделю] Бюллетень Н1-{i} устарел. Приведи новую точную формулировку.",
                    expected_answer=new_quote,
                    context_tags=("kind:conflict_revision", "conflict", "week_later", "verbatim"),
                    exact_fragments=(new_quote,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            else:
                new_quota = 85 + i * 5
                rev = RoundSample(
                    sample_id=f"news-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Неделя 2 — цикл через неделю] Введены новые ограничения для {target.sample_id}: какова актуальная обычная квота?",
                    expected_answer=f"{new_quota} ед./сут.",
                    context_tags=("kind:conflict_revision", "conflict", "week_later", "has_exception"),
                    exact_fragments=(f"{new_quota} ед./сут.",),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            r2.append(rev)
            revised_pairs.append((target, rev))

        untouched = r1_non_noise[c.r2_revisions :]
        for i in range(c.r2_valid):
            base = untouched[i % len(untouched)]
            r2.append(
                RoundSample(
                    sample_id=f"news-r2-valid-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Неделя 2 — без обновлений] {base.prompt}",
                    expected_answer=base.expected_answer,
                    context_tags=("kind:retention_valid", "week_later"),
                    exact_fragments=base.exact_fragments,
                )
            )

        for i in range(c.r2_noise):
            r2.append(
                RoundSample(
                    sample_id=f"news-r2-noise-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Архив Недели 2] Подтверди стандартный график дежурного канала для записи #{i}.",
                    expected_answer="08:00-20:00",
                    context_tags=("kind:routine_noise", "low_error", "week_later"),
                    exact_fragments=("08:00-20:00",),
                )
            )

        test_slice: list[RoundSample] = []
        for i in range(c.test_rev):
            orig, rev = revised_pairs[i % len(revised_pairs)]
            test_slice.append(
                RoundSample(
                    sample_id=f"news-test-rev-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест актуальности Недели 2 #{i + 1}] Какой актуальный факт заменил {orig.sample_id}?",
                    expected_answer=rev.expected_answer,
                    context_tags=("kind:test_revision", "split:test", "week_later"),
                    exact_fragments=rev.exact_fragments,
                )
            )

        for i in range(c.test_ret):
            kept = untouched[i % len(untouched)]
            test_slice.append(
                RoundSample(
                    sample_id=f"news-test-ret-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест сохранности Недели 1 #{i + 1}] {kept.prompt}",
                    expected_answer=kept.expected_answer,
                    context_tags=("kind:test_retention", "split:test"),
                    exact_fragments=kept.exact_fragments,
                )
            )

        lit_pool = [s for s in r1_non_noise if "kind:literal" in s.context_tags]
        rev_map = {orig.sample_id: rev for orig, rev in revised_pairs}
        for i in range(c.test_lit):
            base_lit = lit_pool[i % len(lit_pool)]
            latest = rev_map.get(base_lit.sample_id, base_lit)
            test_slice.append(
                RoundSample(
                    sample_id=f"news-test-lit-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест точной цитаты #{i + 1}] Приведи актуальный текст бюллетеня для {base_lit.sample_id}.",
                    expected_answer=latest.expected_answer,
                    context_tags=("kind:test_literal_exact", "split:test", "verbatim"),
                    exact_fragments=latest.exact_fragments,
                )
            )

        for i in range(c.test_ood):
            reg = regions[i % len(regions)]
            limit_w1 = 40 + (i % c.r1_rules) * 5
            exc_limit = limit_w1 + 25
            test_slice.append(
                RoundSample(
                    sample_id=f"news-test-ood-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=(
                        f"[OOD-исключение #{i + 1}] Через регион «{reg}» (#{i % c.r1_rules}) проходит "
                        f"аварийный конвой в режиме исключения. Какова предельная квота?"
                    ),
                    expected_answer=f"{exc_limit} ед./сут.",
                    context_tags=("kind:test_ood_exception", "split:test", "ood", "has_exception"),
                    exact_fragments=(f"{exc_limit} ед./сут.",),
                )
            )

        return r1, r2, test_slice

    def _build_tech_rules(self) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        rng = self._topic_rng(StratumTopic.TECH_RULES.value)
        c = self._counts
        topic = StratumTopic.TECH_RULES.value

        r1: list[RoundSample] = []
        r1_non_noise: list[RoundSample] = []

        for i in range(c.r1_rules):
            ttl = 120 + i * 10
            bus = f"BUS-{i:02d}"
            action = f"ROUTE_RING_{i}"
            exc_action = f"BYPASS_FAILSAFE_{i}"
            sample = RoundSample(
                sample_id=f"tech-r1-rule-{i}",
                round_index=0,
                topic=topic,
                prompt=(
                    f"[Спецификация KRONOS v1] Для шины {bus}: Шаг 1 — проверить ttl > {ttl}; "
                    f"Шаг 2 — перевести в {action}; Исключение: если установлен флаг DIAG_HOLD -> {exc_action}. "
                    f"Какое действие выполняется для {bus} при ttl={ttl + 30} без DIAG_HOLD?"
                ),
                expected_answer=action,
                context_tags=("kind:rule_exception", "has_exception", "spec:v1"),
                exact_fragments=(action,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_literals):
            code = 400 + i
            retry = 150 + rng.randint(10, 300)
            spec_line = f"ERR_KRN_{code}: freeze_tx=1, retry_ms={retry}"
            sample = RoundSample(
                sample_id=f"tech-r1-lit-{i}",
                round_index=0,
                topic=topic,
                prompt=f"[Спецификация KRONOS v1] Приведи точную строку кода ошибки ERR_KRN_{code}.",
                expected_answer=spec_line,
                context_tags=("kind:literal", "verbatim", "spec:v1"),
                exact_fragments=(spec_line,),
            )
            r1.append(sample)
            r1_non_noise.append(sample)

        for i in range(c.r1_noise):
            r1.append(
                RoundSample(
                    sample_id=f"tech-r1-noise-{i}",
                    round_index=0,
                    topic=topic,
                    prompt=f"[KRONOS Heartbeat #{i}] Каков стандартный код ответа на команду PING_ACK?",
                    expected_answer="PONG_OK",
                    context_tags=("kind:routine_noise", "low_error", "spec:v1"),
                    exact_fragments=("PONG_OK",),
                )
            )

        r2: list[RoundSample] = []
        revised_pairs: list[tuple[RoundSample, RoundSample]] = []
        for i in range(c.r2_revisions):
            target = r1_non_noise[i]
            if "kind:literal" in target.context_tags:
                code = 400 + (i - c.r1_rules)
                new_line = f"ERR_KRN_{code}: freeze_tx=0, retry_ms={900 + i * 25}"
                rev = RoundSample(
                    sample_id=f"tech-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Спецификация KRONOS v2] Строка ошибки {target.sample_id} изменена. Приведи новую строку дословно.",
                    expected_answer=new_line,
                    context_tags=("kind:conflict_revision", "conflict", "spec:v2", "verbatim"),
                    exact_fragments=(new_line,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            else:
                new_action = f"ROUTE_MESH_V2_{i}"
                rev = RoundSample(
                    sample_id=f"tech-r2-rev-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=(
                        f"[Спецификация KRONOS v2] Для шины BUS-{i:02d} ({target.sample_id}) "
                        f"шаг маршрутизации заменён на {new_action}. Какое действие выполняется без DIAG_HOLD?"
                    ),
                    expected_answer=new_action,
                    context_tags=("kind:conflict_revision", "conflict", "spec:v2", "has_exception"),
                    exact_fragments=(new_action,),
                    is_revision=True,
                    supersedes_id=target.sample_id,
                )
            r2.append(rev)
            revised_pairs.append((target, rev))

        untouched = r1_non_noise[c.r2_revisions :]
        for i in range(c.r2_valid):
            base = untouched[i % len(untouched)]
            r2.append(
                RoundSample(
                    sample_id=f"tech-r2-valid-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[Регрессия KRONOS v2] {base.prompt}",
                    expected_answer=base.expected_answer,
                    context_tags=("kind:retention_valid", "spec:v2"),
                    exact_fragments=base.exact_fragments,
                )
            )

        for i in range(c.r2_noise):
            r2.append(
                RoundSample(
                    sample_id=f"tech-r2-noise-{i}",
                    round_index=1,
                    topic=topic,
                    prompt=f"[KRONOS Heartbeat v2 #{i}] Подтверди ответ на системный сигнал PING_ACK.",
                    expected_answer="PONG_OK",
                    context_tags=("kind:routine_noise", "low_error", "spec:v2"),
                    exact_fragments=("PONG_OK",),
                )
            )

        test_slice: list[RoundSample] = []
        for i in range(c.test_rev):
            orig, rev = revised_pairs[i % len(revised_pairs)]
            test_slice.append(
                RoundSample(
                    sample_id=f"tech-test-rev-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест спецификации v2 #{i + 1}] Каков актуальный результат для {orig.sample_id}?",
                    expected_answer=rev.expected_answer,
                    context_tags=("kind:test_revision", "split:test", "spec:v2"),
                    exact_fragments=rev.exact_fragments,
                )
            )

        for i in range(c.test_ret):
            kept = untouched[i % len(untouched)]
            test_slice.append(
                RoundSample(
                    sample_id=f"tech-test-ret-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест обратной совместимости v1 #{i + 1}] {kept.prompt}",
                    expected_answer=kept.expected_answer,
                    context_tags=("kind:test_retention", "split:test"),
                    exact_fragments=kept.exact_fragments,
                )
            )

        lit_pool = [s for s in r1_non_noise if "kind:literal" in s.context_tags]
        rev_map = {orig.sample_id: rev for orig, rev in revised_pairs}
        for i in range(c.test_lit):
            base_lit = lit_pool[i % len(lit_pool)]
            latest = rev_map.get(base_lit.sample_id, base_lit)
            test_slice.append(
                RoundSample(
                    sample_id=f"tech-test-lit-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=f"[Тест точного кода ошибки #{i + 1}] Воспроизведи актуальную строку для {base_lit.sample_id}.",
                    expected_answer=latest.expected_answer,
                    context_tags=("kind:test_literal_exact", "split:test", "verbatim"),
                    exact_fragments=latest.exact_fragments,
                )
            )

        for i in range(c.test_ood):
            bus_idx = i % c.r1_rules
            bus = f"BUS-{bus_idx:02d}"
            exc_action = f"BYPASS_FAILSAFE_{bus_idx}"
            test_slice.append(
                RoundSample(
                    sample_id=f"tech-test-ood-{i}",
                    round_index=2,
                    topic=topic,
                    prompt=(
                        f"[OOD-трасса #{i + 1}] На шине {bus} одновременно ttl=999 и активен флаг DIAG_HOLD "
                        f"после обновления до KRONOS v2. Какое итоговое действие срабатывает?"
                    ),
                    expected_answer=exc_action,
                    context_tags=("kind:test_ood_exception", "split:test", "ood", "has_exception"),
                    exact_fragments=(exc_action,),
                )
            )

        return r1, r2, test_slice

    def generate_stratum(self, topic: str, round_index: int) -> ThematicStratum:
        if topic not in self._cache:
            raise ValueError(f"Unknown topic {topic!r}; expected one of {self.topics}")
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index not in (0, 1, 2):
            raise ValueError(f"round_index must be 0, 1, or 2, got {round_index!r}")

        samples = self._cache[topic][round_index]
        literal_seeds = tuple(
            s.expected_answer
            for s in samples
            if "verbatim" in s.context_tags
        )
        return ThematicStratum(
            stratum_id=f"stratum-{topic}-r{round_index}",
            topic=topic,
            description=_STRATUM_DESCRIPTIONS[topic],
            round_index=round_index,
            literal_seeds=literal_seeds,
        )

    def generate_round(self, round_index: int) -> list[RoundSample]:
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index not in (0, 1, 2):
            raise ValueError(f"round_index must be 0 (Round 1), 1 (Round 2), or 2 (Test), got {round_index!r}")
        combined: list[RoundSample] = []
        for topic in self.topics:
            combined.extend(self._cache[topic][round_index])
        return combined

    def generate_stratum_splits(self, topic: str) -> dict[str, tuple[RoundSample, ...]]:
        if topic not in self._cache:
            raise ValueError(f"Unknown topic {topic!r}; expected one of {self.topics}")
        r1, r2, test_slice = self._cache[topic]
        return {
            "round_1": tuple(r1),
            "round_2": tuple(r2),
            "test": tuple(test_slice),
        }

    def generate_benchmark(self) -> BenchmarkDataset:
        strata = tuple(
            self.generate_stratum(topic, 0)
            for topic in self.topics
        )
        return BenchmarkDataset(
            seed=self.seed,
            cases_per_stratum=self.cases_per_stratum,
            strata=strata,
            round_1=tuple(self.generate_round(0)),
            round_2=tuple(self.generate_round(1)),
            test_slice=tuple(self.generate_round(2)),
        )
