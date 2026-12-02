# README: shared results, tables and plots for the group presentation
# - Loads the saved fits from football_combined_nested_tune.R, it never fits anything itself
# - Run from the project root (open sports-case-studies-67.Rproj), paths are relative to it
# - Before sourcing, football_combined_nested_tune.R must be set to only load:
#       every RERUN switch FALSE, QUICK = FALSE, and every results/combined/<wflow_id>.rds present
#   otherwise this script stops instead of starting a refit that overwrites results/combined/*.rds
# - To change a model or refit: edit and run football_combined_nested_tune.R directly, not from here
# - After sourcing you have its objects (see the README at its top): euro, folds, nested_res,
#       inner_scores, choices, fits, preds, wdl, scores, seed_scores, seed_summary (the default scores:
#       seed means) and finals (the final models)
#   and, if RUN_EXPANDING = TRUE there, the expanding-window results as expanding$wdl, expanding$scores, ... (its Section 14)
#   e.g. filter(scores, model_class == "rf", rule == "range"). Section 0.2 shows what each looks like
# - Put shared plots/tables below, one section each. Personal results go in your own script
# - Save with save_plot(plot, "name") and save_table(df, "name") (Section 0.2), so everything lands in
#       results/combined/plots and results/combined/tables

# Section 0: Load the combined results----
NESTED_TUNE_FILE = "combined/football_combined_nested_tune.R"

# LOAD_ONLY = TRUE makes the nested tune file stop (before fitting anything) if it would refit
# finally = removed again afterwards (even on an error), so running the nested tune file yourself still refits
LOAD_ONLY = TRUE
tryCatch(source(NESTED_TUNE_FILE), finally = rm(LOAD_ONLY))

# Section 0.1: Additional libraries and helpers----
library(ggplot2)
library(stringr)

# collect_all(): run a nestedtune helper on every workflow's result and stack them into one flat table
#   with a wflow_id column, e.g. collect_all(collect_metrics), collect_all(agreement)
#   extra arguments go to the helper: collect_all(collect_metrics, summarize = FALSE)
collect_all = function(helper, ...) {
  nested_res |>
    mutate(out = map(result, \(r) helper(r, ...))) |>
    select(wflow_id, out) |>
    unnest(out)
}

# Section 0.2: What the objects look like----
# A quick tour so we all know how to interact with them. Run it line by line (Ctrl+Enter) the first time,
# set SHOW_OBJECTS = FALSE once you know them so sourcing stays quiet
# glimpse() = one line per column with its type and first values (shorter than str() for tibbles)
SHOW_OBJECTS = FALSE
VIEW_OBJECTS = FALSE # TRUE = also open the flat tables in RStudio's viewer

if (SHOW_OBJECTS) {
  # an algorithm = workflow + selection target + decision rule, e.g. "base_rf | mae | range"
  # seed_summary: the default scores. One row per algorithm per metric: the mean, sd, min and max over
  #   the refit seeds (rf / xg / nnet: 6 seeds; the deterministic ones: their one value, sd 0)
  #   e.g. filter(seed_summary, metric == "accuracy")
  print("seed_summary object:")
  glimpse(seed_summary)

  # seed_scores: what seed_summary averages. One row per algorithm per seed (rf / xg / nnet only),
  #   every score in its own column. Seed 6769 is the main run
  print("seed_scores object:")
  glimpse(seed_scores)

  # scores: the main seed only (6769), one row per metric per algorithm, every algorithm
  #   e.g. filter(scores, metric == "macro_f1") or pivot_wider(names_from = metric, values_from = value)
  print("scores object:")
  glimpse(scores)

  # finals: the final models, fitted on all 6 tournaments (Section 15 of the nested tune file), by name
  #   each has $settings (the algorithm), $params, $t, $tuning_macro_f1 (optimistic) and $fit (a workflow)
  #   predict_final(new_data, finals$pois): one row per match with lambdas, probabilities and the call
  print("finals object:")
  for (name in names(finals)) {
    cat(name, ": ", paste(finals[[name]]$settings, collapse = " | "), ", t = ", finals[[name]]$t, "\n", sep = "")
    print(finals[[name]]$params)
  }

  # wdl: one row per match per algorithm. p_win / p_draw / p_loss from Skellam, the actual result,
  #   and the call under the algorithm's rule at its t (t is picked per outer year)
  print("wdl object:")
  glimpse(wdl)

  # preds: one row per held-out team-game per algorithm. Goals vs the predicted lambda (.pred)
  print("preds object:")
  glimpse(preds)

  # choices: one row per workflow x outer year x target x rule. Which candidate (params_label) and t
  #   each algorithm picked, and its inner macro F1 (inner_f1)
  print("choices object:")
  glimpse(choices)

  # inner_scores: what the choices were made from. One row per workflow x outer year x candidate x
  #   metric: the mean over the 5 inner folds. Metrics: mae, poisson_log_loss, rps, f1_<rule>_<t>
  print("inner_scores object:")
  glimpse(inner_scores)

  # fits: one row per distinct pick (workflow x outer year x candidate), its outer predictions in pred
  #   preds is choices joined to fits, so algorithms that share a pick share its predictions
  print("fits object:")
  glimpse(fits)

  # nested_res: one row per workflow, the nestedtune result in a list column
  print(nested_res)
  #   each result has one row per outer year: splits, .metrics, .selected, .inner_metrics, ...
  #   (outer predictions aren't saved here: preds / fits hold them, refit for every algorithm)
  print(nested_res$result[[which(nested_res$wflow_id == "base_pois")]])
  #   summary() says what the run means: failed folds, what each year selected, the estimate
  print(summary(nested_res$result[[which(nested_res$wflow_id == "base_pois")]]))
  #   all workflows at once: collect_all(<helper>) gives one flat table with a wflow_id column
  print(collect_all(collect_metrics))
  #   Helpers for one result r (e.g. r = nested_res$result[[2]]), all work in collect_all() too:
  #   nestedtune (methods for a nested result):
  #     summary(r)                  what the run means: failed folds, selections, the estimate
  #     collect_metrics(r)          the nested estimate: mean and std_err across the outer years
  #                                 summarize = FALSE: one row per outer year, type = "wide": a column per metric
  #     collect_predictions(r), augment(r), compute_metrics(r, ...)  need saved outer predictions,
  #                                 which we don't keep (save_pred = FALSE): use preds / fits instead
  #     collect_selections(r)       hyperparameters each outer year picked (= target "mae" in choices)
  #     agreement(r)                how often each hyperparameter setting was picked across the outer years
  #     collect_inner_metrics(r)    every candidate's inner-CV score in every outer year (type = "wide" too)
  #     collect_notes(r)            warnings / errors from fitting
  #     collect_extracts(r)         anything saved with control_grid(extract = ...) (we don't save any)
  #     autoplot(r, type = "parameters" or "performance")  plot the selections or the per-year scores
  #     extract_procedure(r)        the settings the run used: $tuner, $grid, $select, $first_metric, $workflow, ...
  #   Final model (one fit on all 6 tournaments, for predicting new data):
  #     f = nested_final_fit(...)   predict(f, new_data), extract_tune_results(f), extract_scored_candidates(f)
  #     predict(r) doesn't work on a nested result: it has no single model, only one per outer year
  #   tune (on a workflow or final fit, not on r itself):
  #     extract_workflow(), extract_fit_parsnip(), extract_fit_engine() (the raw glmnet / ranger / ... object),
  #     extract_recipe(), extract_spec_parsnip(), extract_parameter_set_dials()
  #     select_best(), show_best() work on the inner tune results, e.g. from extract_tune_results(f)

  # folds: one row per outer year, each with its own 5 inner folds (inner_resamples)
  print(folds)
  print(folds$inner_resamples[[1]])
  #   the rows of a split: analysis() = training years, assessment() = the held-out year
  print(count(analysis(folds$splits[[1]]), Year))
  print(count(assessment(folds$splits[[1]]), Year))
}

if (VIEW_OBJECTS && interactive()) {
  View(seed_summary)
  View(seed_scores)
  View(scores)
  View(wdl)
  View(preds)
  View(choices)
  View(fits)
}

# Section 0.3: Saving plots and tables----
# plots go to results/combined/plots/<name>.png, tables to results/combined/tables/<name>.tex
# (the presentation can pull a table in with \input{.../tables/<name>.tex}, so it updates with the results)
PLOT_DIR  = "results/combined/plots"
TABLE_DIR = "results/combined/tables"
dir.create(PLOT_DIR,  showWarnings = FALSE, recursive = TRUE)
dir.create(TABLE_DIR, showWarnings = FALSE, recursive = TRUE)

# save a plot to PLOT_DIR/<name>.png, and show it when running interactively (RStudio)
# (printing under Rscript would dump every plot into a stray Rplots.pdf instead)
save_plot = function(plot, name, width = 8, height = 5) {
  if (interactive()) print(plot)
  ggsave(file.path(PLOT_DIR, paste0(name, ".png")), plot, width = width, height = height, bg = "white")
  invisible(plot)
}

options(knitr.kable.NA = "--")

# save a data frame as a LaTeX (booktabs) table to TABLE_DIR/<name>.tex, ... goes to knitr::kable
#   e.g. save_table(scores, "scores", col.names = c(...), escape = FALSE)
save_table = function(df, name, digits = 3, ...) {
  tab = knitr::kable(df, format = "latex", booktabs = TRUE, digits = digits, linesep = "", ...)
  writeLines(tab, file.path(TABLE_DIR, paste0(name, ".tex")))
  invisible(tab)
}

# Section 0.4: Why nested leave one tournament out: the structure of the data----
# - tournament_table: one obs per {tournament}: its size (16 teams up to 2012, 24 from 2016), goals,
#     draw rate and the spread (sd) of two covariates. The covariates are team minus opponent, so their
#     mean is 0 in every tournament, but their scale changes (e.g. UefaPoints)
# - variance_levels: how the variance of a match's total goals, and of whether it was a draw, splits into
#     between tournaments (how far apart the tournament averages are) and within a tournament (between its
#     matches): a one-way ANOVA per score. The last row tests the between-tournament part
#   tournaments barely differ (about 2% of the variance, not significant): almost all the variation is
#   between matches within a tournament. So the case for holding out whole tournaments isn't that their
#   averages differ. It's the real task (predict a new tournament, with its own format and covariate
#   scale), and that a tournament's matches belong together: a team plays several of them with the same
#   covariates, so a random split of the rows would put some in training and the rest in testing
# match_level: one obs per {match}: its tournament, total goals and whether it was a draw (1 = yes)
match_level = tibble(Tournament = euro$Year[odd],
                     total      = euro$Goals[odd] + euro$Goals[odd + 1],
                     draw       = as.numeric(euro$Goals[odd] == euro$Goals[odd + 1]))
tournament_table = euro |>
  group_by(Tournament = Year) |>
  summarise(Matches          = n() / 2,
            Teams            = n_distinct(Team),
            `Goals per team` = mean(Goals),
            `SD MarketValue` = sd(MarketValue),
            `SD UefaPoints`  = sd(UefaPoints)) |>
  left_join(match_level |> group_by(Tournament) |> summarise(`Draw rate` = mean(draw)), by = "Tournament") |>
  relocate(`Draw rate`, .after = `Goals per team`)
print(tournament_table)
save_table(tournament_table, "tournament_structure", digits = c(0, 0, 0, 2, 3, 2, 0))

# between_within(y): the between-tournament share of y's variance, the within share (the rest), and the
#   p-value of the between part (F test)
between_within = function(y) {
  parts   = anova(lm(y ~ factor(Tournament), data = match_level))
  between = parts[["Sum Sq"]][1] / sum(parts[["Sum Sq"]])
  c(between, 1 - between, parts[["Pr(>F)"]][1])
}
variance_levels = tibble(Level                   = c("between tournaments", "within a tournament (between matches)",
                                                     "p-value, between tournaments"),
                         `Total goals per match` = between_within(match_level$total),
                         `Draw (yes / no)`       = between_within(match_level$draw))
print(variance_levels)
save_table(variance_levels, "variance_levels", digits = c(0, 3, 3))

# Section 0.5: The tuning grids----
# grid_table: one obs per {model class}: each hyperparameter as its range and (number of values), from
#   make_grid() in the nested tune file (base covariates), the settings fixed in the spec, and the grid size
#   (candidates). Every candidate is then scored at every threshold t of each decision rule (last row)
# - log: the values are evenly spaced on the log scale (pois penalty: 10^-3 to 10^-0.5 by 10^0.25)
# - cov: rf's mtry goes up to 7 instead of 6 (one more predictor), so 84 candidates instead of 72
format_range = function(name, v) {
  v = sort(unique(v))
  log_spaced = length(v) > 2 && all(v > 0) && sd(diff(log10(v))) < 1e-9 && sd(diff(v)) > 1e-9
  sprintf("%s: %s to %s (%d%s)", name, signif(min(v), 3), signif(max(v), 3), length(v), if (log_spaced) ", log" else "")
}
# fixed_settings(spec): the arguments set to a value (not tune()) in the spec and its engine, minus the
#   thread counts
fixed_settings = function(spec) {
  args = c(spec$args, spec$eng_args)
  args = args[!map_lgl(args, \(a) is.null(rlang::quo_get_expr(a)) || rlang::is_call(rlang::quo_get_expr(a), "tune"))]
  args = args[!names(args) %in% c("num.threads", "nthread")]
  paste(c(spec$engine, paste(names(args), map_chr(args, \(a) format(rlang::quo_get_expr(a))), sep = " = ")),
        collapse = "\n")
}
specs = list(pois = pois_spec, rf = rf_spec, xg = xg_spec, nnet = nnet_spec)
grid_table = imap(specs, \(spec, m) {
  grid = make_grid(m, n_pred = length(predictor_sets$base))
  tibble(Model = m, `Engine (fixed settings)` = fixed_settings(spec),
         `Hyperparameters: range (values)` = paste(imap_chr(grid, \(v, name) format_range(name, v)), collapse = "\n"),
         Candidates = as.character(nrow(grid)))
}) |>
  list_rbind() |>
  add_row(Model = "decision rule", `Engine (fixed settings)` = "",
          `Hyperparameters: range (values)` = rules |>
            filter(rule != "argmax") |>
            group_by(rule) |>
            summarise(entry = format_range(paste0("t (", first(rule), ")"), t)) |>
            pull(entry) |>
            paste(collapse = "\n"),
          Candidates = paste("x", paste(unique(count(filter(rules, rule != "argmax"), rule)$n), collapse = " / "),
                             "per rule")) # each candidate at every t
print(grid_table, width = Inf)
# one entry per line in the .tex: \n -> \newline (works in the p{} columns), so kable can't escape the
#   cells itself (escape = FALSE) and the underscores are escaped here instead
grid_table |>
  mutate(across(everything(), \(x) gsub("\n", " \\newline ", gsub("_", "\\_", x, fixed = TRUE), fixed = TRUE))) |>
  save_table("tuning_grids", align = c("l", "p{4.5cm}", "p{6cm}", "r"), escape = FALSE)

# Section 1: Headline: model class x decision rule x selection target----
# headline: seed_summary on base covariates (plus the baselines), with the factors in display order.
#   Every score is the mean over the 6 refit seeds (seed_summary, from the nested tune file's Section 13)
#   ("none" = algorithms with nothing to tune: the null model and the historical frequency baseline)

target_order = c("none", "mae", "poisson_log_loss", "rps", "macro_f1")
model_order  = c("pois", "rf", "xg", "nnet", "null", "historical") # top to bottom in the plots
headline = seed_summary |>
  filter(covariates %in% c("base", "none")) |>
  mutate(target = factor(target, target_order),
         rule = factor(rule, c("argmax", "range", "p_draw")),
         model_class = factor(model_class, rev(model_order))) # ggplot draws the first level at the bottom

# Appendix tables: every algorithm on base covariates, the seed means of the scores side by side
# - one table per model class (12 rows, one slide each), one for the two baselines, and one with
#     everything (for a written report)
# - Draws called: one decimal when it's a seed mean that isn't whole (rf / xg / nnet average 6 seeds)
# - in the slides: \rtable{appendix_pois} etc. (booktabs tabulars, no float, so they fit \rtable)
target_labels = c(none = "--", mae = "MAE", poisson_log_loss = "Poisson NLL", rps = "RPS",
                  macro_f1 = "macro F1 (joint)")
# to_appendix(df): seed_summary rows (long) -> one obs per algorithm x covariates, the scores formatted
covariate_labels = c(none = "--", base = "base", cov = "+ AgeFitDiff")
to_appendix = function(df) df |>
  filter(metric %in% c("draws_called", "accuracy", "draw_recall", "draw_precision", "draw_f1", "macro_f1", "rps",
                       "brier", "mae", "rmse", "poisson_nll")) |>
  select(model_class, target, rule, covariates, metric, mean) |>
  pivot_wider(names_from = metric, values_from = mean) |>
  mutate(model_class = factor(model_class, model_order), target = factor(target, target_order),
         rule = factor(rule, c("argmax", "range", "p_draw"))) |>
  arrange(model_class, target, rule, covariates) |>
  transmute(Model            = as.character(model_class),
            Target           = target_labels[as.character(target)],
            Rule             = as.character(rule),
            Covariates       = covariate_labels[covariates],
            `Draws called`   = if_else(draws_called == round(draws_called), sprintf("%.0f", draws_called),
                                       sprintf("%.1f", draws_called)), # a seed mean can be e.g. 0.2
            Accuracy         = accuracy,
            `Draw recall`    = draw_recall,
            `Draw precision` = draw_precision,
            `Draw F1`        = draw_f1,
            `Macro F1`       = macro_f1,
            RPS              = rps,
            Brier            = brier,
            MAE              = mae,          # goal-level scores: historical predicts no goals, so "--"
            RMSE             = rmse,
            `Poisson NLL`    = poisson_nll) |>
  # scores as text with 3 decimals, so every table prints them alike (kable would print a column of
  #   zeros as "0"). NA stays NA, printed as "--"
  mutate(across(Accuracy:`Poisson NLL`, \(x) if_else(is.na(x), NA, sprintf("%.3f", x))))
appendix_table = to_appendix(headline) |> select(-Covariates) # all base (or none for the baselines)

# save_appendix(df, name): text columns left-aligned, numbers right-aligned
save_appendix = function(df, name) {
  save_table(df, name, align = if_else(names(df) %in% c("Model", "Target", "Rule", "Covariates"), "l", "r"))
}
for (m in c("pois", "rf", "xg", "nnet")) {
  save_appendix(filter(appendix_table, Model == m) |> select(-Model), paste0("appendix_", m))
}
save_appendix(filter(appendix_table, Model %in% c("null", "historical")) |> select(-Target),
              "appendix_baselines")
save_appendix(appendix_table, "appendix_all")
print(appendix_table, n = Inf, width = Inf)

# Section 1.1: Pareto front: draw F1 vs accuracy (the model choice)----
# Every algorithm on base covariates (seed means), with the historical baseline for reference
# - the front: the algorithms no other algorithm beats on both draw F1 and accuracy. Choosing a point on
#     it is a preference (how much accuracy a caught draw is worth), decided as a team, not a statistical test
# - draw_precision: of the draws called, the share that were draws (compare with the draw base rate)
# - front points are numbered by id, the same id in the figure and its table
n_matches = n_test_rows / 2                                            # one call per match: 246
n_draws   = sum(distinct(wdl, Year, match_id, actual)$actual == "draw")

# on_front(x, y): TRUE for the points no other point beats on both x and y (higher = better on both)
on_front = function(x, y) map2_lgl(x, y, \(xi, yi) !any(x >= xi & y >= yi & (x > xi | y > yi)))

# front_data: one obs per {algorithm}, the seed means of the front's scores side by side
#   (draw_precision is NA for algorithms that call no draws; draw_f1 is 0 for them)
front_data = headline |>
  filter(metric %in% c("accuracy", "draw_recall", "draws_called", "draw_precision", "draw_f1", "macro_f1", "rps"),
         model_class != "null") |>
  select(algorithm, model_class, target, rule, metric, mean) |>
  pivot_wider(names_from = metric, values_from = mean)

# make_front(x): the front on score x and accuracy, one obs per algorithm on it, from fewest to most draws
#   called (id = its label in the plot)
make_front = function(x) {
  front_data |>
    filter(model_class != "historical") |>
    filter(on_front(.data[[x]], accuracy)) |>
    arrange(draws_called) |>
    mutate(id = row_number()) |>
    select(id, model_class, target, rule, draws_called, accuracy, draw_recall, draw_precision, draw_f1,
           macro_f1, rps)
}

front_draw_f1     = make_front("draw_f1")
print(front_draw_f1, width = Inf)
cat("draw base rate:", round(n_draws / n_matches, 3), "\n")

# the draw F1 front for the paper: model class, selection target and decision rule spelled out (the same
#   names as in its figure, plot_front_pub below), scores as text with 3 decimals ("--" for no precision)
#   model_names / target_names / rule_names: the code names written out, for this table and the figure
model_names  = c(pois = "Poisson", rf = "Random Forest", xg = "XGBoost", nnet = "Neural Net")
target_names = c(macro_f1 = "Macro F1", poisson_log_loss = "Poisson NLL", mae = "MAE", rps = "RPS")
rule_names   = c(argmax = "Argmax", range = "Range Threshold", p_draw = "P(Draw) Threshold")
front_draw_f1 |>
  transmute(id,
            `Model class`      = model_names[as.character(model_class)],
            `Selection target` = target_names[as.character(target)],
            `Decision rule`    = rule_names[as.character(rule)],
            `Draws called`     = if_else(draws_called == round(draws_called), sprintf("%.0f", draws_called),
                                         sprintf("%.1f", draws_called)), # a seed mean can be e.g. 59.3
            Accuracy           = accuracy,
            `Draw recall`      = draw_recall,
            `Draw precision`   = draw_precision,
            `Draw F1`          = draw_f1,
            `Macro F1`         = macro_f1) |>
  mutate(across(Accuracy:`Macro F1`, \(x) if_else(is.na(x), NA, sprintf("%.3f", x)))) |>
  save_table("pareto_front_draw_f1", align = "rlllrrrrrr")

# draw F1 vs accuracy: the main publication figure (plot_front_pub)
# - no subtitle: the paper's caption explains the grey points, the x and the seed means
# - equal units on both axes (0.1 draw F1 is as long as 10 percentage points of accuracy), so a front's
#     slope is still the accuracy lost per unit of draw F1 gained, but cropped to where the data is
# - accuracy in percent (a share of matches); draw F1 stays on 0 to 1 (a harmonic mean, not a share)
# - each front point: its id above it (the id in the table) and a left-justified label below the front
#     (model in bold, then target and rule), joined to its top left corner by an angled line.
#     The numbers (draws called, recall, precision) are in the table instead
#   label_pos: one obs per front id, the top left corner of its label (data units), placed by hand
# historical_point: the historical baseline, drawn as a cross for reference
historical_point = filter(front_data, model_class == "historical")
plot_front_pub = function(front, label_pos, xlim = c(0, 0.54), ylim = c(0.30, 0.55), text_size = 3.2) {
  others = front_data |>
    filter(model_class != "historical") |>
    anti_join(front, by = c("model_class", "target", "rule"))
  # the bold model name and the plain target / rule lines are two layers at the same spot: the plain one
  #   starts with an empty line so it lands under the model name
  labels = front |>
    left_join(label_pos, by = "id") |>
    mutate(model = model_names[as.character(model_class)],
           rest  = paste0("\n", target_names[as.character(target)], "\n", rule_names[as.character(rule)]))
  ggplot(front, aes(draw_f1, accuracy)) +
    geom_point(data = others, color = "grey70", size = 1.8) +
    geom_segment(data = labels, aes(xend = label_x, yend = label_y + 0.005), color = "grey55", linewidth = 0.35) +
    geom_line(color = "grey20", linewidth = 1.1) +
    geom_point(color = "#2c7fb8", size = 3.4) +
    geom_text(aes(label = id), vjust = -0.9, size = text_size, fontface = "bold") +
    geom_text(data = labels, aes(label_x, label_y, label = model), hjust = 0, vjust = 1, size = text_size,
              lineheight = 0.95, fontface = "bold") +
    geom_text(data = labels, aes(label_x, label_y, label = rest), hjust = 0, vjust = 1, size = text_size,
              lineheight = 0.95) +
    geom_point(data = historical_point, shape = 4, size = 3.2, stroke = 0.8) +
    annotate("text", x = historical_point$draw_f1 + 0.014, y = historical_point$accuracy,
             label = "Historical Frequencies", hjust = 0, size = text_size) +
    scale_x_continuous(breaks = seq(0, 1, 0.1), labels = scales::label_number(accuracy = 0.1),
                       expand = expansion(add = 0.01)) +
    scale_y_continuous(breaks = seq(0, 1, 0.05), labels = scales::label_percent(accuracy = 1),
                       expand = expansion(add = 0.005)) +
    coord_fixed(ratio = 1, xlim = xlim, ylim = ylim) +
    labs(x = "Draw F1", y = "Accuracy", title = "Pareto Front: Draw F1 vs. Accuracy") +
    theme_bw(base_size = 11) +
    theme(panel.grid.minor = element_blank())
}
draw_f1_label_pos = tibble(id = 1:4, label_x = c(0.03, 0.155, 0.285, 0.41), label_y = 0.39)
save_plot(plot_front_pub(front_draw_f1, draw_f1_label_pos), "pareto_front_draw_f1", width = 6.5, height = 3.9)

# Section 1.2: Factor effects in the core grid----
# The core grid: model class (4) x target (4) x rule (3) = 48 algorithms on base covariates, LOTO, one
#   seed mean per algorithm (a cell). It's fully crossed, so a factor's effect can be read off matched
#   cells: algorithms that differ only in that factor
# Scores: accuracy, draw recall, draw precision, macro F1 and draws called. Draw precision only exists with
#   a threshold rule (argmax calls no draws), so it's left out wherever argmax is involved
# No significance tests: the cells share the same 246 matches. For scale, one algorithm's accuracy or
#   macro F1 has an SE of about 0.03 over those matches
effect_metrics = c("accuracy", "draw_recall", "draw_precision", "macro_f1", "draws_called")
effect_labels  = c(accuracy = "Accuracy", draw_recall = "Draw recall", draw_precision = "Draw precision",
                   macro_f1 = "Macro F1", draws_called = "Draws called")

# core_cells: one obs per {model class} x {target} x {rule} x {score}
core_cells = headline |>
  filter(target != "none", metric %in% effect_metrics) |>
  transmute(model_class = as.character(model_class), target = as.character(target),
            rule = as.character(rule), metric, value = mean) |>
  # argmax: a few seeds of rf / xg / nnet call 1 or 2 draws, which gives a meaningless precision
  mutate(value = if_else(metric == "draw_precision" & rule == "argmax", NA, value))
stopifnot(nrow(distinct(core_cells, model_class, target, rule)) == 48)

# save_effects(df, name): text columns left-aligned, the score columns right-aligned
save_effects = function(df, name) {
  save_table(df, name, align = if_else(names(df) %in% c("Term", "Model class", "Contrast"), "l", "r"))
}

# effects(factor, ref, by): the factor's levels against its reference level ref, within matched cells
#   (the same levels of the other factors), and with by: separately per level of by (an interaction:
#   does the factor's effect depend on by?)
#   each entry: the mean difference over the matched cells, and (k/n) = how many of the n were higher
#   (higher is better for every score except draws called, which only says how many)
effects = function(factor, ref, by = NULL) {
  others    = setdiff(c("model_class", "target", "rule"), factor)
  reference = core_cells |>
    filter(.data[[factor]] == ref) |>
    select(all_of(others), metric, ref_value = value)
  core_cells |>
    filter(.data[[factor]] != ref) |>
    inner_join(reference, by = c(others, "metric")) |>
    mutate(delta = value - ref_value) |>
    filter(!is.na(value)) |>                    # draw precision of argmax
    group_by(across(all_of(c(by, factor))), metric) |>
    # round first (+ 0 turns -0 into 0), so a mean of e.g. -0.04 draws prints as +0.0, not -0.0
    # no difference at all (draw precision against argmax, which has none): the level's own mean, with *
    summarise(entry = if (all(is.na(delta))) {
                sprintf("%.3f*", mean(value))
              } else if (first(metric) == "draws_called") {
                sprintf("%+.1f (%d/%d)", round(mean(delta), 1) + 0, sum(delta > 0), n())
              } else {
                sprintf("%+.3f (%d/%d)", round(mean(delta), 3) + 0, sum(delta > 0), n())
              },
              .groups = "drop") |>
    mutate(Contrast = paste(.data[[factor]], "vs", ref)) |>
    pivot_wider(names_from = metric, values_from = entry) |>
    select(any_of(by), Contrast, any_of(effect_metrics)) |>
    rename(any_of(c(`Model class` = "model_class")), any_of(setNames(effect_metrics, effect_labels)))
}

# main effects: a threshold rule vs argmax (16 matched cells each), range vs p_draw (16, the one rule
#   contrast with a draw precision: argmax calls no draws, so it has none), each target vs mae (12 each),
#   each model class vs pois (12 each)
# * (draw precision against argmax): argmax calls (almost) no draws, so its draw precision is undefined and
#   the entry is the threshold rule's own mean draw precision, not a difference (the report prints "--"
#   there instead). For reference, calling draws at random gives the draw rate, 72/246 = 0.293
effects_main = bind_rows(effects("rule", "argmax"),
                         effects("rule", "p_draw") |> filter(Contrast == "range vs p_draw"),
                         effects("target", "mae"),
                         effects("model_class", "pois")) |>
  select(Contrast, any_of(unname(effect_labels))) # the same column order as the other tables
print(effects_main, width = Inf)
save_effects(effects_main, "effects_main")

# Section 2: Sub-experiments: seed noise and the AgeFitDiff covariate----
# rf / xg / nnet are random: refit with another seed (Section 13 of the nested tune file, nothing
#   re-tuned), the same pick scores a little differently. pois and null are deterministic
# seed_noise: one obs per {model class}: over its algorithms with a threshold rule (argmax calls almost no
#   draws, so it has no draw precision to vary), the median seed sd and, in brackets, the median range
#   (max - min over the 6 seeds), from seed_summary. Compare with the differences between algorithms
#   (e.g. the effects tables): a gap smaller than the seed range can come from the seed alone
seed_noise = seed_summary |>
  filter(covariates == "base", model_class %in% c("rf", "xg", "nnet"), rule != "argmax",
         metric %in% effect_metrics) |>
  group_by(`Model class` = model_class, metric) |>
  summarise(entry = sprintf(if (first(metric) == "draws_called") "%.1f (%.1f)" else "%.3f (%.3f)",
                            median(sd, na.rm = TRUE), median(max - min, na.rm = TRUE)),
            .groups = "drop") |>
  pivot_wider(names_from = metric, values_from = entry) |>
  select(`Model class`, any_of(effect_metrics)) |>
  rename(any_of(setNames(effect_metrics, effect_labels)))
print(seed_noise, width = Inf)
save_effects(seed_noise, "seed_noise")

# AgeFitDiff: does adding the age covariate help? It only ran with target mae (Section 9 of the nested
#   tune file), so each cov algorithm is compared with the same model class and rule on base covariates
#   (seed means): 3 matched pairs per model class, 12 in all
# agefitdiff_effect: one obs per {model class} (+ all): the mean difference cov minus base, and (k/n) = in
#   how many pairs it went up. The scores of the effects tables (Section 1.2), plus MAE: a covariate
#   changes the goal model first, and MAE measures that directly. Up is better for every score except MAE
#   (lower = better) and draws called (only says how many). Draw precision: threshold rules only (argmax
#   calls ~no draws)
age_metrics = c(effect_metrics, "mae")
age_labels  = c(effect_labels, mae = "MAE")
age_pairs = seed_summary |>
  filter(target == "mae", model_class %in% c("pois", "rf", "xg", "nnet"), metric %in% age_metrics) |>
  mutate(mean = if_else(metric == "draw_precision" & rule == "argmax", NA, mean)) |>
  select(covariates, model_class, rule, metric, mean) |>
  pivot_wider(names_from = covariates, values_from = mean) |>
  mutate(delta = cov - base) |>
  filter(!is.na(delta))
agefitdiff_effect = bind_rows(age_pairs, mutate(age_pairs, model_class = "all")) |>
  group_by(`Model class` = model_class, metric) |>
  summarise(entry = if (first(metric) == "draws_called") {
              sprintf("%+.1f (%d/%d)", round(mean(delta), 1) + 0, sum(delta > 0), n())
            } else {
              sprintf("%+.3f (%d/%d)", round(mean(delta), 3) + 0, sum(delta > 0), n())
            },
            .groups = "drop") |>
  pivot_wider(names_from = metric, values_from = entry) |>
  arrange(factor(`Model class`, c(model_order, "all"))) |>
  select(`Model class`, any_of(age_metrics)) |>
  rename(any_of(setNames(age_metrics, age_labels)))
print(agefitdiff_effect, width = Inf)
save_effects(agefitdiff_effect, "agefitdiff_effect")



