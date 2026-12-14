# How the agent works

The model decides **what** to compute and puts the result into words. Code does everything else: it reads the file,
corrects column names, picks the exact statistical test, computes, draws, checks every figure and formats the numbers.

## One turn

```
request (any language)
  │  agent.ask
  ▼
[PLAN]    the model writes a short JSON in English: charts, stats, model, queries, columns, actions, missing, study, answer
  │  protocol/complete.py   what the plan left half done (table below)
  │  protocol/computed.py   new columns are calculated first, so the other keys can use them
  │  agent._second_look     [CHECK] formulas on columns the request does not name: do the data really hold what it asks?
  │  protocol/plan.py       column names anchored to the real ones; goal + data -> exact test; model block -> engine block
  │  template.py, repair.py chart template -> spec, with mechanical repairs before asking the model again
  ▼
engines   stats/  modelos/  queries.py  builder.py          (pure code, no model)
  │  protocol/digest.py     results -> labelled English text, verdict first
  ▼
[ANSWER]  the model writes 1-4 sentences in the language of the chat
  │  stats/verificar.py     every figure must come from a result, and nothing is "significant" without a test that says so;
  │                         otherwise one rewrite, then the engine's own sentence
  │  protocol/language.py   number format of the chat language; invented currencies removed; an answer in another language is rewritten
  ▼
chat
```

Shortcuts: a request that only draws or rearranges charts gets one sentence (`[SAY]`) instead of `[ANSWER]`. A question
about a result already in the conversation ("can I trust that model?") is answered directly in `[PLAN]`, and the answer
is only accepted if all its figures were already there.

## Which tool does what

| The user wants | Plan key | Code that does it |
|---|---|---|
| To see something | `charts` | `template.py` → `builder.py` |
| Which columns go most with one | `queries` with `op: corr` and `col` | `queries.py` |
| A descriptive figure, quality, nulls | `queries` (`describe`, `quantiles`, `agg`, `missing`, `quality`...) | `queries.py` |
| One custom figure (a percentage, a ratio) | `queries` with `op: calc` | `formulas.py` through `protocol/computed.py` |
| A value per row that is not in the file | `columns` | `formulas.py` through `protocol/computed.py` |
| To test, compare or relate | `stats` with a `goal` | `protocol/plan.py` picks the test, `stats/` runs it |
| To predict, forecast or explain a column | `model` | `modelos/` (regression, GLM, ARIMA, ETS...) |
| A complete study with several steps | `study: true` | `estudio/chat.py` runs the whole plan of `estudio/` and writes the conclusions |
| To arrange the board | `actions` | `board.py` |
| Something the data do not have | `missing` | the answer says so and offers the closest thing |

### From goal to test

`protocol/plan.py` has one function per goal. The data decide, and the reason travels with the result.

| Goal | Tests it chooses from |
|---|---|
| `normality` | Shapiro-Wilk, Anderson-Darling |
| `fits`, `best_distribution` | goodness of fit, ranking by AIC |
| `same_distribution` | two-sample Kolmogorov-Smirnov, Kruskal-Wallis, chi-square |
| `equal_variance` | Levene |
| `compare` | Welch t, Mann-Whitney, ANOVA, Kruskal-Wallis, paired t, Wilcoxon, Friedman, two proportions, chi-square |
| `association` | Pearson, Spearman, Kendall, chi-square; with `control`: partial correlation, Mantel-Haenszel |
| `one_value` | one-sample t, Wilcoxon, variance, proportion |
| `sample_size`, `seasonality`, `stationarity`, `autocorrelation` | power, STL, ADF + KPSS, Ljung-Box |

Rules that go beyond one test, also in `plan.py`:

- **Several factors, one column** (`joint_model`): "is it weight or power?" or "is there a gap once rank is taken into
  account?" also fits one regression with all the factors, because separate tests cannot tell them apart.
- **Same subject in every group** (`Columns.subject`): an identifier that appears once per group makes the test paired.
- **Several rows per person** (`repeated_rows`): the answer is told that p-values are too optimistic.
- **One-sided tests** only when the request says which side should be higher (`higher`).

### Part of the rows

`stats`, `model` and `queries` take the same `filters` as a chart. `data_board/subset.py` is the only place that applies
them: it corrects the values ("austin" -> "Austin"), reads two values of one column as "either of them", and returns the
request to the model when a value does not exist. A filter whose value the question names but that the plan wrote in one
place only is applied to its charts, tests and model too (`subset.share`), so a test of all the subjects is never told as
the one of Maths. The test is chosen with those rows, not with the whole file. The
resolved filter is saved inside the request (`filtros`), so a chart reopened later computes the same, and a change to a
model of one city is still about that city.

### Plans completed by code

| Situation | What code does | Where |
|---|---|---|
| A column of figures that stayed as text ("7,9" with "NP", "3:51:51", "1h 49m") is needed as a number | creates it with `number()` (durations in minutes) and uses that one | `complete.read_figures` |
| A chart by a time of day with a bar per minute | draws it by hour | `complete.read_figures` |
| A count or percentage with a condition, next to a bar with all the rows | the bar uses the condition | `complete.count_by_condition` |
| "Next month" on daily data | turns the horizon into periods of the series, and gives the total when the data are sums | `plan.periods_ahead` |
| A date that describes each row (hired on, born on) against a number | rank correlation, not a time series | `plan._compare` |
| A model with only its target, and two or more columns named in the request | those are the predictors, unless it says "apart from" | `agent.ask` |
| The same quantity in kWh and MWh, or € and $ | units of one kind are converted to the most frequent; of different kinds, none is read | `checks.figures` |
| Origin counted by destination ("the most repeated trip") | the pair is counted | `complete._pairs` |
| A yes/no model of a column with three or more values | the value asked about against the rest; if it is not clear which, the model is asked | `complete._one_against_the_rest`, `event_problems` |
| One value of a grouping column named in the request ("when Real Madrid plays") | that value against the rest, in either column if two hold it | `complete._named_against_the_rest` |
| "Which team does better than its budget suggests?" | the rows furthest above and below the fitted line are added to the model result | `digest.stand_outs` |
| A ratio is computed but the chart draws one of its parts | the chart draws the ratio | `complete._draw_the_new_column` |
| A predictor that the filter leaves with one value | it is dropped | `agent._run_modelo` |
| "With 1 decimal" in the request and a formula without `round` | the last new column is rounded | `computed._rounded` |
| "Time (min)" computed with `hours_between`, or the other way round | the unit in the name decides the function | `computed._unit_of_the_name` |
| `weekday` or `month_name` in a Spanish chat | the names come out in Spanish | `computed.add_columns` |
| A filter `!= null` | becomes a condition that only the filled rows meet | `complete._not_empty` |
| Rows without a figure in a custom calculation | the value with only the complete rows is given too | `computed._complete_rows` |
| A formula with unescaped quotes breaks the JSON | the quotes are mended before asking again | `llm.extract_json` |
| "By hour of the day" or "which weekday?" drawn by calendar date | the chart uses a column with that part of the date | `complete._parts_of_the_date` |
| A new column written among the charts or the queries | it is moved to `columns` | `complete._columns_in_their_place` |
| A calculated column with a few values on another scale | a warning reaches the answer | `computed.describe` |

### What the data do not have

The guide asks the model to check first that the data hold everything the question names, and to write `missing`
otherwise. Code backs it up where it can: `computed.invented` rejects a formula whose constants are neither in the
request nor in the column names ("gas * 0.08" when nobody gave a price). Arithmetic, time and unit conversions are
allowed, and "21 %" also covers 0.21, 1.21 and 0.79. The model tends to use a similar column in silence (honey for pollen),
so when a plan computes with columns the request does not name, `_second_look` asks it one short question, `[CHECK]`: do the
data hold what was asked? If not, the calculation is dropped and the answer says what is missing. Automatic predictors leave out row numbers and any column that
determines the target (`define_la_respuesta` in `modelos/diseno.py`). Codes such as 0/1 reach the model with a note that
the data do not say what they mean (`unexplained`).

### The user always wins

- Naming a test ("use Kruskal-Wallis", "non-parametric") keeps that test. A test the model adds by itself is ignored.
- Naming a model type, an ARIMA order, predictors or a transformation switches that part to manual.
- `base` starts from a fitted model and changes only what was asked: transforming one predictor keeps the others
  (`keep_the_rest`). `action: compare` puts 2-4 options side by side; an option that does not say its columns takes those
  of the fitted model (`complete_comparison`).

## Languages

English inside: prompts, JSON keys, digests. The chat language is a `Language` object in `protocol/language.py` with its
number format, everyday words and the program's own sentences. To add one, create it there and add it to `LANGUAGES`.
The engines keep Spanish identifiers and card texts; `protocol/vocabulary.py` is the only translation table.

## Speed rules

1. The system message (guide + dataset profile) is identical in every call and never changes during a conversation, so
   the server reads it once. Anything that changes goes in the user message, including calculated columns.
   On the first request only the guide is marked, so opening another file reads its profile and not the guide again.
2. The history is stored word for word as it was sent. Over 36,000 characters, half of it is dropped at once.
3. No JSON schema is sent to Strata, which has no grammar and would paste it into the prompt. Other servers get it.
4. A rule that code can enforce does not go in the guide: each line of it is read for every new dataset.

## Decisions where speed, quality and memory pull apart

Measured on an M4 Pro with 24 GB. The question counts are small, so differences of a few points are noise.

| Choice | For | Against | Decision |
|---|---|---|---|
| Reasoning before answering, low | nothing measurable: 62 % of the points in the 28 studies, against 60-66 % without it | 38 % slower, 73 % more tokens | off |
| The same, high (Qwen4 has no medium level) | hard formulas: 50 of 60 against 42, in a set where half the requests had failed before; 10 won, 2 lost | 19 s per request against 7, some over a minute | off by default; a candidate for an option the user switches on for one question |
| Short answers (1-4 sentences) | 13 s per study instead of 49 | less detail; the figures stay in the result card | short |
| A guide of about 10,000 characters | the model knows every tool; read once and cached | about 22 s the first time the server starts | keep it, pin it, and move rules to code |
| Letting code choose the test | right far more often, and faster | a new goal needs a resolver | code; a test the user names always wins |
| Checking automatic smoothing against one with trend | forecasts of growing series stop being flat | a few tenths of a second per model | check it |
| A second call when a figure cannot be traced | no invented figure reaches the user | one more answer (about 4 s) in those cases | keep it |
| The second look at formulas (`[CHECK]`) | impossible requests caught: 40 of 40 in mix1-4 (36 before), 21 of 21 in lote1-3 | about half a second to a second per formula request; now and then it rejects a good formula (1 in the last 240) | keep it, only for formulas on columns the request does not name |
| Speculative decoding (MTP) in the server | drafts several tokens per step | no gain here: 30.6 and 30.3 tokens/s with it, 31.2 and 31.8 without; answers 7.0-7.2 s against 6.6-6.7 s; same memory (12 GB) and same 48/48 | keep it off on a 24 GB Mac, where most experts are read from the SSD |
| Fine-tuning | could shorten the guide | training needs the memory of the server, a new model to maintain, and the failures seen were missing tools or rules, not wrong language | not done |

## Known limits

- Formulas: "total X per total Y" is sometimes answered with the mean of the ratio of each row, and a running total or a
  change from the previous row is sometimes left at its intermediate column.
- Percentages are accepted on either base: "34 % less" was written for a value that is 25 % lower (34 % is the increase the other way).
- The figures of an answer are checked, but not comparisons in words ("more than half of" was written for a 44 %).
- "Is the mean 100?" is at times answered with the mean alone, without the one-sample test.
- "Are the variations of A and B indistinguishable?" is at times read as a comparison of distributions or of means.
- With grammar-constrained servers (llama.cpp, LM Studio) `columns` is not offered: the schema lists the column names
  beforehand, so a new one could not be used in the same answer.
- The agent can add calculated columns but has no action to delete them.
- A complete study that compares groups does not control for other columns; its text says so.
- In an English chat the titles and quality lines of a study are still in Spanish.
- One impossible date (30 February) leaves the whole column as text, on purpose, so that no value is lost; ages and
  intervals cannot be computed from it until the file is corrected.
- A win rate per team when the teams are in two columns (home and away) covers only one of them.
- A column that mixes units told apart by another column (€/t and €/kg) is averaged as it is; the answer usually warns.
- Whole-number codes (1, 2, 3 for a category) enter the models as numbers unless the request says otherwise.
- `formula_agent.py` is the earlier two-call version of calculated columns. The app does not use it; only
  `tests/eval_formulas.py` does.
- Messages about data quality reach the model in Spanish because the interface shows the same text.

## Changing something

| To change | Edit | Check with |
|---|---|---|
| What the model is told | `protocol/guide.py` | the benches below, then `pytest` |
| Which test is chosen | a resolver in `protocol/plan.py` | `tests/test_protocol.py` |
| What the model reads about a result | `protocol/digest.py` | `tests/test_agent_stats.py` |
| A new test | `stats/`, then `vocabulary.py`, `plan.py` and `digest.py` | reference values in `tests/` |

## Benches with the real model

All in `tests/banco_agente/`, with the server running. Their data are not in the repository (StatQA is GPL-3.0).

| Script | What it measures |
|---|---|
| `correr_statqa.py --split dev` | which test and columns the plan chooses, 300 questions; `extended_metric.py` scores it |
| `run_cases.py --answers` | 120 questions in Spanish of every kind, with the figures and the language of the answer |
| `wild.py` | no score: 192 free questions on 62 files; `--talk` chains those of each file, to be read |
| `conversations.py` | 32 turns that depend on the previous ones: follow-ups, changes of model, corrections |
| `run_formulas.py --bank mix5` | calculated columns, single figures and questions the data cannot answer |
| `correr_conclusiones.py --modo completo` | 28 studies with a written reference: the interpretation |

Read the answers as well as the score. The worst errors found so far (a model built on the row number, an invented price)
were in answers the score gave as good.
