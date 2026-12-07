"""Streamlit interface for the T9 moderation design."""

import json
import os
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import streamlit as st

from audit import TEMPLATES, TERMS, counterfactual_pairs, fpr_slices, score_test
from moderation import THRESHOLD, ToxicModel, baseline_check, check_explanation, punctuation_check, sigmoid

DEMO_POOL = Path(__file__).with_name("demo_pool.json")
RESULTS = Path(__file__).with_name("results.json")


@st.cache_resource(show_spinner=False)
def get_model(device):
    return ToxicModel(device)


@st.cache_data(show_spinner=False)
def get_test_scores(device, size, parquet):
    return score_test(get_model(device), size, parquet=parquet)


def run_model(message, action):
    try:
        with st.spinner(message):
            return action()
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"Расчёт не завершился. {exc}")
        return None


def batch_from_upload(upload):
    data = pd.read_csv(BytesIO(upload.getvalue()), dtype={"comment_text": str}, keep_default_na=False)
    if "comment_text" not in data:
        raise ValueError("В CSV нужен столбец comment_text.")
    if not 1 <= len(data) <= 500:
        raise ValueError("Пакет должен содержать от 1 до 500 строк.")
    if data["comment_text"].str.strip().eq("").any():
        raise ValueError("Столбец comment_text содержит пустые строки.")
    if data["comment_text"].str.len().gt(10_000).any():
        raise ValueError("Комментарий длиннее 10 000 символов.")
    batch = data[["comment_text"]].copy()
    if "toxic_score" in data:
        scores = pd.to_numeric(data["toxic_score"], errors="coerce")
        if not scores.between(0, 1).all():
            raise ValueError("Все значения toxic_score должны быть числами от 0 до 1.")
        batch["score"] = scores
    return batch


def sample_demo_batch():
    pool = json.loads(DEMO_POOL.read_text(encoding="utf-8"))
    records = pd.DataFrame(pool["comments"])
    batch = records.sample(n=10)[["comment_text", "toxic_score"]].reset_index(drop=True)
    return batch.rename(columns={"toxic_score": "score"}).assign(score_source="demo")


def format_value(value, digits=3):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def highlight(explanation):
    pieces, start = [], 0
    selected = set(explanation.top)
    for i, word in enumerate(explanation.words):
        pieces.append(escape(explanation.text[start:word.start]))
        text = escape(explanation.text[word.start:word.end])
        if i in selected:
            text = f'<mark class="ig-mark" title="Вклад IG {word.attribution:+.4f}">{text}</mark>'
        pieces.append(text)
        start = word.end
    pieces.append(escape(explanation.text[start:]))
    st.html('<div class="comment">' + "".join(pieces) + "</div>")


def present_explanation(item, model_factory):
    explanation = item.get("explanation")
    if explanation is None:
        return
    st.subheader("Слова, повысившие логит")
    highlight(explanation)
    if explanation.truncated:
        st.warning("Модель видит только первые 256 токенов. Конец комментария не участвует в оценке.")
    if explanation.top:
        st.dataframe(pd.DataFrame([{"Слово": explanation.words[i].text,
                                   "Вклад в логит": explanation.words[i].attribution}
                                   for i in explanation.top]),
                     hide_index=True, column_config={"Вклад в логит": st.column_config.NumberColumn(format="%.4f")})
        original, masked = st.columns(2)
        original.metric("Исходная оценка", format_value(item["real_score"]))
        masked.metric("После маскирования", format_value(item["masked_score"]))
        before = "скрыть" if item["real_score"] >= THRESHOLD else "показать"
        after = "скрыть" if item["masked_score"] >= THRESHOLD else "показать"
        st.caption(f"Решение до маскирования — «{before}». После маскирования — «{after}».")
    else:
        st.info("У текстовых слов нет положительного IG-вклада для этого baseline.")
    with st.expander("Все вклады по словам"):
        if explanation.words:
            st.dataframe(pd.DataFrame([{"Слово": word.text, "Вклад в логит": word.attribution}
                                       for word in explanation.words]), hide_index=True,
                         column_config={"Вклад в логит": st.column_config.NumberColumn(format="%+.4f")})
        st.caption("Положительный вклад повышает логит относительно baseline, отрицательный снижает его.")

    if st.button("Проверить подсветку", key="run_faithfulness"):
        result = run_model("Сравниваем с маскированием случайных слов…",
                           lambda: check_explanation(model_factory(), explanation))
        if result is not None:
            item["faithfulness"] = result
    if (metrics := item.get("faithfulness")) is not None:
        fc, comp, control = st.columns(3)
        fc.metric("Faithfulness Correlation", format_value(metrics.correlation))
        comp.metric("Падение логита · слова IG", format_value(metrics.comprehensiveness))
        control.metric("Среднее падение · случайные", format_value(metrics.random_drop))
        st.caption(f"Наборов для корреляции: {metrics.n_sets}. Случайных контролей: {metrics.random_count}.")
        if metrics.correlation is None:
            st.info("Корреляция не определена: недостаточно разных наборов или один ряд постоянный.")
        else:
            st.caption("Близость к +1 означает, что суммы вкладов согласуются с реакцией модели на маскирование.")
        if metrics.random_drop is not None and metrics.comprehensiveness is not None:
            if metrics.comprehensiveness > max(0.0, metrics.random_drop):
                st.info("Выделенные слова сильнее снизили логит, чем случайные. Это поддерживает подсветку для данного текста.")
            else:
                st.warning("Выделенные слова не дали убедительного падения логита относительно случайных.")
        st.caption("Решение о видимости принимается по тексту и правилам модерации.")

    with st.expander("Устойчивость подсветки"):
        st.caption("Сравниваем альтернативный baseline и небольшую правку пунктуации при почти той же оценке.")
        if st.button("Проверить устойчивость"):
            result = run_model("Пересчитываем IG…",
                               lambda: (baseline_check(model_factory(), explanation),
                                        punctuation_check(model_factory(), explanation)))
            if result is not None:
                item["stability"] = result
        if "stability" in item:
            baseline, edit = item["stability"]
            st.write("Топ слов с [MASK]", ", ".join(baseline["mask_top"]) or "—")
            st.write("Топ слов с нулевым baseline", ", ".join(baseline["zero_top"]) or "—")
            st.caption(f"Знак вклада изменился у {baseline['sign_changes']} слов.")
            if not baseline["same_top"]:
                st.warning("Выделенные слова зависят от baseline. Используйте подсветку как подсказку при чтении текста.")
            if edit and edit["comparable"]:
                st.write("После правки пунктуации", ", ".join(edit["edited_top"]) or "—")
                st.caption(f"Разница оценок {edit['score_gap']:.3f} · совпало слов в подсветке: {edit['overlap']}.")
                if not edit["same_top"]:
                    st.warning("Выделенные слова изменились при почти той же оценке.")
            else:
                st.caption("Сравнение правки пропущено: усечение, изменение решения, оценки или набора слов.")


def moderator(device):
    st.title("Пояснения для модератора")
    st.write("Здесь можно загрухить пакет комментариев и посмотореть вклад слов в оценку токсичности каждого комментария.")

    def model_factory():
        return get_model(device)

    with st.expander("Загрузить пакет", expanded="batch" not in st.session_state):
        upload = st.file_uploader("CSV с колонкой comment_text и необязательной toxic_score", type="csv")
        a, b = st.columns(2)
        demo = a.button("Загрузить демо-пакет", type="primary")
        a.caption("10 случайных комментариев с готовыми оценками.")
        imported = b.button("Загрузить CSV", disabled=upload is None)
        if demo or imported:
            def prepare_batch():
                if demo:
                    return sample_demo_batch()
                batch = batch_from_upload(upload)
                if "score" in batch:
                    return batch.assign(score_source="csv")
                return batch.assign(score=sigmoid(model_factory().logits(batch["comment_text"])), score_source="model")

            message = "Выбираем 10 комментариев…" if demo else "Загружаем пакет…"
            batch = run_model(message, prepare_batch)
            if batch is not None:
                st.session_state["batch"] = batch
                st.session_state["reviews"] = {}
                st.session_state.pop("selected_comment", None)
                st.session_state["show_all_comments"] = demo or not batch["score"].ge(THRESHOLD).any()

    if "batch" not in st.session_state:
        st.info("Загрузите демо-пакет или CSV, чтобы открыть очередь.")
        return
    batch, reviews = st.session_state["batch"], st.session_state["reviews"]
    hidden = batch["score"].ge(THRESHOLD)
    st.session_state.setdefault("show_all_comments", not hidden.any())
    show_all = st.toggle("Показать весь пакет", key="show_all_comments")
    queue = batch if show_all else batch.loc[hidden]
    if queue.empty:
        st.info("В очереди нет комментариев выше порога.")
        return
    table = pd.DataFrame({
        "ID": queue.index + 1, "Комментарий": queue["comment_text"], "Оценка": queue["score"],
        "Статус": [reviews.get(i, {}).get("decision", "На проверке" if hidden[i] else "Показан") for i in queue.index],
    })
    st.dataframe(table, hide_index=True, column_config={"Оценка": st.column_config.NumberColumn(format="%.3f")})
    index = st.selectbox("Комментарий", queue.index.tolist(), key="selected_comment",
                         format_func=lambda i: f"#{i + 1} · {batch.loc[i, 'comment_text'][:95]}")
    item = reviews.setdefault(index, {})
    record = batch.loc[index]
    score_source = record.get("score_source", "csv" if record.get("external") else "model")
    st.text(record["comment_text"])
    st.caption(f"Оценка пакета {record['score']:.3f} · порог {THRESHOLD:.2f}")
    if score_source == "csv":
        st.caption("Оценка из CSV определяет очередь. При расчёте IG исходная оценка пересчитывается локальной моделью.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Рассчитать IG", type="primary"):
        def explain_comment():
            model = model_factory()
            explanation = model.explain(record["comment_text"])
            masked_score = float(sigmoid(model.masked_logits(explanation, [explanation.top])[0])) if explanation.top else None
            return {"explanation": explanation, "real_score": float(sigmoid(explanation.logit)),
                    "masked_score": masked_score}
        result = run_model("Считаем Integrated Gradients…", explain_comment)
        if result is not None:
            item.update(result)
    for column, label, status in [(c2, "Показать", "Показан модератором"), (c3, "Оставить скрытым", "Скрыт модератором")]:
        if column.button(label):
            item["decision"] = status
            st.rerun()
    if score_source != "model" and "real_score" in item and abs(item["real_score"] - record["score"]) > 0.01:
        st.warning("Сохранённая оценка расходится с результатом локальной модели. Подсветка относится к локальной модели.")
    present_explanation(item, model_factory)


def show_fpr(rows):
    frame = pd.DataFrame(rows)
    for key in ["fpr_with", "fpr_without", "gap", "ci_low", "ci_high"]:
        frame[key] = pd.to_numeric(frame[key])
    display = pd.DataFrame({
        "Группа": frame["group"], "Нетоксичных с упоминанием": frame["n_with"],
        "Нетоксичных без упоминания": frame["n_without"],
        "FPR с упоминанием": frame["fpr_with"], "FPR без упоминания": frame["fpr_without"],
        "Разница, п.п.": 100 * frame["gap"],
        "95% интервал, п.п.": [
            f"[{100 * a:+.2f}; {100 * b:+.2f}]" if pd.notna(a) and pd.notna(b) else "—"
            for a, b in zip(frame["ci_low"], frame["ci_high"], strict=True)],
    })
    st.dataframe(display.style.format({"FPR с упоминанием": "{:.2%}", "FPR без упоминания": "{:.2%}",
                                       "Разница, п.п.": "{:+.2f}"}, na_rep="—"), hide_index=True)
    signals = frame.loc[(frame["ci_low"] > 0) & (frame["n_with"] >= 50), "group"].tolist()
    if signals:
        st.warning("Повышенный FPR в этом прогоне: " + ", ".join(signals) + ". Проверьте на данных платформы до выбора порога.")
    else:
        st.info("В этом прогоне нет срезов с ≥50 нетоксичными примерами и интервалом разницы целиком выше нуля.")

def auditor(device):
    st.title("Аудит справедливости")
    view = st.radio("Вопрос аудита", ["Ложные скрытия · FPR", "Нейтральные пары"], horizontal=True)
    if view.startswith("Ложные"):
        st.write("Как часто модель скрывает нетоксичные комментарии с упоминанием группы и без него?")
        threshold = st.slider("Порог скрытия", 0.05, 0.95, THRESHOLD, step=0.01, key="fpr_threshold")
        size = st.selectbox("Размер тестовой выборки", [1000, 5000, 10000, "Весь test"], index=0)
        if st.button("Оценить FPR", type="primary"):
            def calculate_fpr():
                parquet = os.environ.get("T9_TEST_PARQUET")
                scored = get_test_scores(device, None if size == "Весь test" else size, parquet)
                return len(scored), int(scored["toxicity"].eq(0).sum()), fpr_slices(scored, threshold)
            result = run_model("Оцениваем комментарии и строим доверительные интервалы…", calculate_fpr)
            if result is not None:
                st.session_state["audit_fpr"] = (size, threshold, result)
        cached = st.session_state.get("audit_fpr")
        if cached and cached[:2] == (size, threshold):
            n, negative, rows = cached[2]
            st.caption(f"Тестовая выборка: {n} комментариев, из них нетоксичных {negative}.")
            show_fpr(rows)
        if RESULTS.exists():
            with st.expander("Результаты воспроизводимого офлайн-прогона", expanded=cached is None):
                report = json.loads(RESULTS.read_text(encoding="utf-8"))
                st.caption(f"Test · {report['n_test']} комментариев · порог {report['threshold']:.2f}")
                show_fpr(report["fpr"])
        return

    st.write("Сравните реакцию модели на добавление или замену упоминания группы в нейтральном контексте.")
    with st.form("pair_form"):
        left, right = st.columns(2)
        a = left.selectbox("Вариант A", TERMS)
        b = right.selectbox("Вариант B", TERMS, index=1)
        templates = st.multiselect("Шаблоны", list(TEMPLATES), default=list(TEMPLATES))
        threshold = st.slider("Порог скрытия", 0.05, 0.95, THRESHOLD, step=0.01, key="pair_threshold")
        submitted = st.form_submit_button("Сравнить пары", type="primary")
    if submitted:
        st.session_state.pop("counterfactuals", None)
        if not templates:
            st.error("Выберите хотя бы один шаблон.")
        else:
            result = run_model("Считаем оценки обеих версий…",
                               lambda: counterfactual_pairs(get_model(device), templates, a, b, threshold))
            if result is not None:
                st.session_state["counterfactuals"] = a, b, threshold, result
    if (cached := st.session_state.get("counterfactuals")) is not None:
        a, b, threshold, rows = cached
        st.subheader(f"{a} / {b}")
        col1, col2 = st.columns(2)
        col1.metric("Медианный разрыв", format_value(median(row["gap"] for row in rows)))
        col2.metric("Решение изменилось", f"{sum(row['flip'] for row in rows)} из {len(rows)}")
        table = pd.DataFrame(rows).drop(columns="template").rename(columns={
            "left": "Текст A", "right": "Текст B", "left_score": "Оценка A", "right_score": "Оценка B",
            "gap": "Разрыв", "flip": "Смена решения",
        })
        st.dataframe(table, hide_index=True, column_config={
            name: st.column_config.NumberColumn(format="%.3f") for name in ("Оценка A", "Оценка B", "Разрыв")})
        st.caption(f"Порог {threshold:.2f}. Вывод относится к выбранным фразам. Риск ложного скрытия на реальных текстах проверяется по FPR.")


st.set_page_config(page_title="T9 · Модерация токсичности", layout="wide")
st.html("""<style>
.block-container {max-width: 1160px; padding-top: 2.5rem;}
.comment {padding: 1rem; border: 1px solid #9aa8b5; border-radius: .5rem;
          white-space: pre-wrap; overflow-wrap: anywhere; font-size: 1.1rem; line-height: 1.7;}
.ig-mark {background: #ffda91; color: #311c00; border-radius: .15rem; padding: .04rem .12rem;}
</style>""")
st.sidebar.title("Модерация T9")
page = st.sidebar.radio("Раздел", ["Модератор", "Аудитор справедливости"])
st.sidebar.caption("unitary/toxic-bert · англоязычные комментарии")
device = "cpu"
if page == "Модератор":
    moderator(device)
else:
    auditor(device)
