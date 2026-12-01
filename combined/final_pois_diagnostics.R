# README: diagnostics of the chosen final model, pois | macro_f1 | p_draw (finals$pois)
# - The final model is a lasso Poisson regression of a team's goals in a match, fitted on all 6 tournaments
#     (Section 15 of football_combined_nested_tune.R). Win / draw / loss come from the Skellam distribution
#     of the goal difference, and a draw is called when P(draw) > t
# - This script checks the model's assumptions and shows what it learned:
#     1. coefficients (what the lasso kept) and effect plots (what they mean in expected goals)
#     2. variance = mean (equidispersion), the Poisson assumption
#     3. the goal distribution: Poisson QQ plot and observed vs expected goal counts
#     4. log-linearity of each predictor, and a test of a cubic MarketValue term
#     5. Skellam: are the two teams' goals in a match independent, and does it get the draws right?
#     6. the confusion matrix of the held-out calls
# - Sections 1-5 check the final model on the data it was fitted on (that's the model being diagnosed).
#     Section 6 uses the held-out predictions (outer folds), the honest view of its calls
# - Run from the project root. It only loads results (LOAD_ONLY), it never refits the nested tuning
# - Saves to results/combined/plots and results/combined/tables, every name starting with final_pois_

# Section 0: Load----
LOAD_ONLY = TRUE
tryCatch(source("combined/football_combined_nested_tune.R"), finally = rm(LOAD_ONLY))
library(ggplot2)
stopifnot(!is.null(finals$pois)) # fitted by running football_combined_nested_tune.R directly

final     = finals$pois
fit       = final$fit
lvls_wdl  = c("win", "draw", "loss")
PLOT_DIR  = "results/combined/plots"
TABLE_DIR = "results/combined/tables"
options(knitr.kable.NA = "--")

# save_plot / save_table: as in community_plots_result_pres.R, with the final_pois_ prefix added
save_plot = function(plot, name, width = 8, height = 5) {
  if (interactive()) print(plot)
  ggsave(file.path(PLOT_DIR, paste0("final_pois_", name, ".png")), plot, width = width, height = height, bg = "white")
  invisible(plot)
}
save_table = function(df, name, digits = 3, ...) {
  tab = knitr::kable(df, format = "latex", booktabs = TRUE, digits = digits, linesep = "", ...)
  writeLines(tab, file.path(TABLE_DIR, paste0("final_pois_", name, ".tex")))
  invisible(tab)
}

# fitted: one obs per {team-match}: euro plus the final model's expected goals (lambda) and the Pearson
#   residual (Goals - lambda) / sqrt(lambda), which has mean 0 and variance 1 if the model is right
fitted = euro |>
  mutate(.row          = row_number(),
         lambda        = predict(fit, new_data = euro)$.pred,
         resid_pearson = (Goals - lambda) / sqrt(lambda))

# Section 1: Coefficients and effects----
# - coefficient: the change in log expected goals per sd of the predictor (the recipe standardizes them),
#     holding the others fixed. exp(coefficient) = the factor expected goals are multiplied by per sd
#     The lasso sets some to exactly 0: those predictors aren't used
# - effects table: what a 1 sd advantage in one predictor does, starting from an evenly matched game
#     (covariates are team minus opponent, so all 0 = evenly matched; see the table's comment below)
coefficients = tidy(extract_fit_parsnip(fit)) |>
  transmute(Term = term, Coefficient = estimate, `Goals multiplier per sd` = exp(estimate),
            Kept = if_else(estimate != 0, "yes", "no (0)"))
print(coefficients)
save_table(coefficients, "coefficients")

plot_coefficients = coefficients |>
  filter(Term != "(Intercept)") |>
  ggplot(aes(`Goals multiplier per sd`, reorder(Term, `Goals multiplier per sd`), color = Kept)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "grey40") +
  geom_point(size = 3) +
  scale_color_manual(values = c(yes = "#2c7fb8", `no (0)` = "grey60")) +
  labs(x = "expected goals multiplied by, per sd of the predictor", y = NULL,
       title = "Final Poisson model: coefficients (as goal multipliers per sd)",
       subtitle = paste0("lasso, penalty = ", signif(final$params$penalty, 3), "; 1 = no effect"))
save_plot(plot_coefficients, "coefficients", width = 7, height = 4)

# effect_grid(variable): one obs per value of variable over its observed range (1st to 99th percentile),
#   every other predictor at a typical match
typical = euro |> summarise(across(all_of(base_predictors), \(x) 0)) |> mutate(GroupStage = 1)
effect_grid = function(variable) {
  values = if (n_distinct(euro[[variable]]) <= 2) sort(unique(euro[[variable]]))
           else seq(quantile(euro[[variable]], 0.01), quantile(euro[[variable]], 0.99), length.out = 100)
  typical |>
    select(-all_of(variable)) |>
    crossing(!!variable := values) |>
    mutate(variable = variable, value = .data[[variable]])
}
# effects: one obs per predictor: a 1 sd advantage in it alone, starting from an evenly matched game
#   - beta_k (the coefficient): the change in log expected goals per sd (additive on the log scale)
#   - Team goal multiplier exp(beta_k): the team's expected goals are multiplied by it
#   - Goal ratio multiplier exp(2 beta_k): the opponent's row has the opposite sign, so its expected goals are
#       divided by exp(beta_k) at the same time and the team / opponent ratio moves twice as far.
#       GroupStage is shared by both teams (not team minus opponent), so no ratio ("-")
#   - Delta P(win) / P(draw) / P(loss): the change in the Skellam probabilities. The first row (evenly matched)
#       gives the probabilities themselves. Only these depend on the starting point (the multipliers don't)
#   predictors the lasso set to 0: everything after the coefficient is "-" (no effect)
#   each match is predicted through the fitted workflow (recipe included), as a pair of rows: the team's
#     view, then the opponent's, as in euro
norm_sd = tidy(extract_recipe(fit), number = 1) |>
  filter(statistic == "sd") |>
  select(Term = terms, sd = value)
even_pair = bind_rows(typical, typical)
pair_probs = function(pair) {
  lambda = predict(fit, new_data = pair)$.pred
  wdl_probs(lambda[1], lambda[2])
}
p_even = pair_probs(even_pair)
# advantage_probs(variable, sd): the probabilities when the team is 1 sd ahead on variable, others even
advantage_probs = function(variable, sd) {
  sign = if (variable == "GroupStage") c(1, 1) else c(1, -1)
  pair = even_pair
  pair[[variable]] = pair[[variable]] + sign * sd
  pair_probs(pair)
}
# kept(x): x for the predictors the lasso kept, NA (printed "-") for the ones it set to 0
kept = \(x, coefficient) if_else(coefficient == 0, NA, x)
signed = \(x) sprintf("%+.3f", x)
effects = coefficients |>
  filter(Term != "(Intercept)") |>
  left_join(norm_sd, by = "Term") |>
  mutate(probs = map2(Term, sd, advantage_probs)) |>
  unnest(probs) |>
  arrange(desc(abs(Coefficient))) |>
  transmute(Predictor                                        = Term,
            `$\\hat\\beta_k$`                                = sprintf("%.3f", Coefficient),
            `Team goal multiplier $e^{\\hat\\beta_k}$`        = kept(sprintf("%.3f", exp(Coefficient)), Coefficient),
            `Goal ratio multiplier $e^{2\\hat\\beta_k}$`      = kept(if_else(Term == "GroupStage", NA, sprintf("%.3f", exp(2 * Coefficient))),
                                                                Coefficient),
            `$\\Delta$P(win)`                                  = kept(signed(p_win - p_even$p_win), Coefficient),
            `$\\Delta$P(draw)`                                 = kept(signed(p_draw - p_even$p_draw), Coefficient),
            `$\\Delta$P(loss)`                                 = kept(signed(p_loss - p_even$p_loss), Coefficient))
effects = bind_rows(tibble(Predictor = "Evenly matched", `$\\Delta$P(win)` = sprintf("%.3f", p_even$p_win),
                           `$\\Delta$P(draw)` = sprintf("%.3f", p_even$p_draw),
                           `$\\Delta$P(loss)` = sprintf("%.3f", p_even$p_loss)),
                    effects) |>
  select(all_of(names(effects))) |> # bind_rows put the first row's columns first
  mutate(across(everything(), \(x) coalesce(x, "-")))
print(effects)
# escape = FALSE for the LaTeX in the column names (no other cell has LaTeX special characters)
save_table(effects, "effects", align = "lrrrrrr", escape = FALSE)

# Section 1.1: Lasso diagnostics----
# The lasso has no standard errors or p-values, so these are the usual ways to read one:
# - coefficient path: every coefficient against the penalty. Big penalty = all 0; as it shrinks, the
#     predictors enter one by one (the most useful first). The dashed line is the chosen penalty
#   the glmnet fit holds the whole path: coef() = one column of coefficients per penalty it tried
engine    = extract_fit_engine(fit)
coef_path = as.matrix(coef(engine))[-1, , drop = FALSE] |> # -1: drop the intercept
  t() |>
  as_tibble() |>
  mutate(lambda = engine$lambda) |>
  pivot_longer(-lambda, names_to = "term", values_to = "estimate")
plot_path = ggplot(coef_path, aes(lambda, estimate, color = term)) +
  geom_hline(yintercept = 0, color = "grey60") +
  geom_vline(xintercept = final$params$penalty, linetype = "dashed") +
  geom_line(linewidth = 0.8) +
  scale_x_log10() +
  labs(x = "penalty (log scale)", y = "coefficient (log expected goals per sd)", color = NULL,
       title = "Lasso coefficient path: final Poisson model",
       subtitle = paste0("dashed: the chosen penalty (", signif(final$params$penalty, 3),
                         "); right = more penalty, fewer predictors"))
save_plot(plot_path, "coefficient_path", width = 8, height = 5)

# - predictor correlations: with correlated predictors the lasso tends to keep one and drop the others,
#     so a dropped predictor isn't useless: its information may already be in a kept one
#   (GroupStage is left out: it's 0 / 1 and uncorrelated with the others by design)
continuous = setdiff(base_predictors, "GroupStage")
correlations = as_tibble(cor(euro[continuous]), rownames = "Predictor")
print(correlations)
save_table(correlations, "correlations", digits = 2)

# - tuning curve: macro F1 over the 6 held-out tournaments for every candidate (penalty x mixture) at
#     the chosen threshold t, from the final model's tuning (Section 15 of the nested tune file). It's
#     the score the pick was made on, so it's optimistic, but its shape shows how sharp the choice was
tuning_curve = final$tuning_scores |>
  filter(.metric == sprintf("f1_%s_%.3f", final$settings$rule, final$t))
plot_tuning = ggplot(tuning_curve, aes(penalty, mean, color = factor(mixture))) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1.5) +
  geom_point(data = semi_join(tuning_curve, final$params, by = c("penalty", "mixture")),
             shape = 21, size = 5, color = "black", stroke = 1) +
  scale_x_log10() +
  labs(x = "penalty (log scale)", y = "macro F1 (6 held-out tournaments)", color = "mixture",
       title = "Tuning curve: final Poisson model",
       subtitle = paste0("at the chosen t = ", final$t, "; circled: the pick; mixture 1 = lasso, 0 = ridge"))
save_plot(plot_tuning, "tuning_curve", width = 8, height = 5)

# - selection stability: refit the final model (same penalty and mixture) on bootstrap samples of the
#     data and count how often each predictor is kept (coefficient not 0). Whole matches are resampled,
#     so a match's two rows stay together. A predictor kept in ~100% of samples is a stable choice; one
#     kept in about half could easily have gone either way
#   also each coefficient's median and 90% interval over the samples (0 when dropped)
N_BOOT = 500
final_wf = finalize_workflow(extract_workflow(wf_set, final$settings$wflow_id), final$params)
set.seed(6769)
boot_coefs = map_dfr(seq_len(N_BOOT), \(b) {
  matches = sample(unique(euro$match_id), replace = TRUE)
  rows    = unlist(map(matches, \(m) which(euro$match_id == m)))
  tidy(extract_fit_parsnip(fit(final_wf, euro[rows, ]))) |>
    mutate(boot = b)
})
selection_stability = boot_coefs |>
  filter(term != "(Intercept)") |>
  group_by(Predictor = term) |>
  summarise(`Kept (share of samples)` = mean(estimate != 0),
            `Median coefficient`      = median(estimate),
            `5%`                      = quantile(estimate, 0.05),
            `95%`                     = quantile(estimate, 0.95)) |>
  left_join(coefficients |> select(Predictor = Term, `Final coefficient` = Coefficient), by = "Predictor") |>
  arrange(desc(`Kept (share of samples)`))
print(selection_stability)
save_table(selection_stability, "selection_stability")

# the figure for the paper: in the theme of the draw F1 front (community_plots_result_pres.R), no
#   subtitle (the caption gives N_BOOT, the penalty and the mixture), coloured by whether the final model
#   kept the predictor (as in the effects table)
plot_stability = selection_stability |>
  mutate(final = if_else(`Final coefficient` != 0, "Kept in Final Model", "Removed in Final Model")) |>
  ggplot(aes(`Kept (share of samples)`, reorder(Predictor, `Kept (share of samples)`), fill = final)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * `Kept (share of samples)`)), hjust = -0.2, size = 3.5) +
  scale_fill_manual(values = c(`Kept in Final Model` = "#2c7fb8", `Removed in Final Model` = "grey70"),
                    name = NULL) +
  scale_x_continuous(breaks = seq(0, 1, 0.25), labels = scales::label_percent(),
                     expand = expansion(mult = c(0, 0.08))) +
  coord_cartesian(xlim = c(0, 1), clip = "off") +
  labs(x = "Share of Bootstrap Samples Keeping the Predictor", y = NULL,
       title = "Lasso Selection Stability") +
  theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        legend.position = "bottom", legend.box.spacing = unit(2, "pt"), legend.margin = margin(0, 0, 0, 0))
save_plot(plot_stability, "selection_stability", width = 6.5, height = 3.4)

# Section 2: Variance = mean (equidispersion)----
# A Poisson count's variance equals its mean, so variance / mean should be about 1
#   (> 1: overdispersion, goals vary more than Poisson allows, so its probabilities are too confident;
#    < 1: underdispersion, they vary less)
# - all rows: the sample variance of goals / their sample mean, over every team-match. The simplest
#     version, but it mixes strong and weak teams, whose different expected goals add variance on their
#     own, so it's above 1 even if every match is exactly Poisson
# - within bins: rows split into 10 equal-count bins by the model's expected goals (lambda), so each bin
#     holds matches with about the same mean; the variance / mean of each bin, and their average
# - Pearson: the model's version of the same ratio, each row against its own expected goals:
#     sum of (Goals - lambda)^2 / lambda, divided by (n - p), p = the non-zero coefficients incl. the intercept
# - the plot: each bin's mean against its variance; Poisson puts the points on the line variance = mean
n_coef        = sum(coefficients$Coefficient != 0)
mean_variance = fitted |>
  mutate(bin = ntile(lambda, 10)) |>
  group_by(bin) |>
  summarise(mean_lambda = mean(lambda), mean_goals = mean(Goals), var_goals = var(Goals), n = n())
dispersion_table = tibble(
  Check            = c("all rows: variance / mean of goals",
                       "within bins of similar expected goals: mean of the 10 variance / mean ratios",
                       "Pearson: sum of (goals - lambda)^2 / lambda over n - p"),
  `Variance / mean` = c(var(fitted$Goals) / mean(fitted$Goals),
                        mean(mean_variance$var_goals / mean_variance$mean_goals),
                        sum(fitted$resid_pearson^2) / (nrow(fitted) - n_coef)),
  `Poisson says`    = "1")
print(dispersion_table)
save_table(dispersion_table, "dispersion")
plot_mean_variance = ggplot(mean_variance, aes(mean_goals, var_goals)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey40") +
  geom_point(aes(size = n), color = "#2c7fb8") +
  coord_equal(xlim = c(0, max(mean_variance$var_goals, mean_variance$mean_goals) * 1.05),
              ylim = c(0, max(mean_variance$var_goals, mean_variance$mean_goals) * 1.05)) +
  scale_size_area(max_size = 5, guide = "none") +
  labs(x = "mean goals in the bin", y = "variance of goals in the bin",
       title = "Variance vs mean of goals",
       subtitle = "rows binned by expected goals (10 equal-count bins); dashed: variance = mean (Poisson)")
save_plot(plot_mean_variance, "mean_variance", width = 6, height = 6)

# Section 3: The goal distribution----
# - Poisson QQ plot (as in week 4): observed goals against the quantiles of the fitted model. Every row has
#     its own lambda_i, so the model's distribution of goals is the mixture of the Poisson(lambda_i):
#     F(k) = mean over rows of ppois(k, lambda_i); quantile(p) = the smallest k with F(k) >= p, at the
#     plotting positions p = ppoints(n). Points on the 45-degree line: the model reproduces the goals
# - goal_counts: the same comparison as numbers: how many team-matches had 0, 1, 2, ... goals, against the
#     expected number (sum over rows of dpois(k, lambda_i)). Too few expected 0s = zero inflation
k_max = max(fitted$Goals) + 3
k     = 0:k_max
mix_cdf     = sapply(k, \(kk) mean(ppois(kk, fitted$lambda)))
theoretical = sapply(ppoints(nrow(fitted)), \(p) k[which(mix_cdf >= p)[1]])
plot_qq = tibble(theoretical = theoretical, observed = sort(fitted$Goals)) |>
  count(theoretical, observed) |>
  ggplot(aes(theoretical, observed)) +
  geom_abline(slope = 1, intercept = 0, color = "grey50", linetype = "dashed") +
  geom_point(aes(size = n), color = "#2c7fb8", alpha = 0.8) +
  geom_text(aes(label = n), nudge_x = 0.35, hjust = 0, size = 3.5, color = "grey30") +
  scale_x_continuous(breaks = k) +
  scale_y_continuous(breaks = k) +
  scale_size_area(max_size = 12, guide = "none") +
  coord_equal(xlim = c(-0.3, max(theoretical, fitted$Goals) + 0.8), ylim = c(-0.3, max(fitted$Goals) + 0.3)) +
  labs(title = "Poisson QQ plot: final model",
       subtitle = "fitted Poisson mixture quantiles; labels = number of team-matches",
       x = "theoretical quantile (Poisson)", y = "observed goals") +
  theme_minimal(base_size = 13)
save_plot(plot_qq, "qq", width = 7, height = 7)

goal_counts = tibble(Goals = 0:5) |>
  mutate(Observed = map_int(Goals, \(g) if (g < 5) sum(fitted$Goals == g) else sum(fitted$Goals >= 5)),
         Expected = map_dbl(Goals, \(g) if (g < 5) sum(dpois(g, fitted$lambda))
                                        else sum(ppois(4, fitted$lambda, lower.tail = FALSE))),
         Goals    = if_else(Goals == 5, "5+", as.character(Goals)))
print(goal_counts)
save_table(goal_counts, "goal_counts", digits = 1)

# Section 4: Log-linearity of each predictor----
# The model assumes log(expected goals) is a straight line in every predictor. If it's right, the
#   Pearson residuals average 0 at every value of every predictor (and of lambda itself)
# - plot: rows split into 10 equal-count bins per predictor (GroupStage: its 2 values), the mean Pearson
#     residual per bin +/- 2 SE, and a loess curve. Flat around 0 = fine; a curve = a missing nonlinearity
#   includes the predictors the lasso removed: a pattern there would mean it's missing in another form
loglinear = fitted |>
  select(resid_pearson, lambda, all_of(base_predictors)) |>
  pivot_longer(-resid_pearson, names_to = "variable", values_to = "x") |>
  group_by(variable) |>
  mutate(bin = if (n_distinct(x) <= 10) as.integer(factor(x)) else ntile(x, 10)) |>
  ungroup()
loglinear_bins = loglinear |>
  group_by(variable, bin) |>
  summarise(x_mean = mean(x), resid_mean = mean(resid_pearson), resid_se = sd(resid_pearson) / sqrt(n()),
            .groups = "drop")
plot_loglinear = ggplot(loglinear_bins, aes(x_mean, resid_mean)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_smooth(data = filter(loglinear, variable != "GroupStage"), aes(x, resid_pearson),
              method = "loess", formula = y ~ x, se = FALSE, color = "#de2d26", linewidth = 0.6) +
  geom_pointrange(aes(ymin = resid_mean - 2 * resid_se, ymax = resid_mean + 2 * resid_se)) +
  facet_wrap(~ factor(variable, c("lambda", base_predictors)), scales = "free_x") +
  coord_cartesian(ylim = c(-1, 1)) +
  labs(title = "Log-linearity check: final Poisson model",
       subtitle = "binned mean Pearson residual (+/- 2 SE), red: loess; lambda = fitted expected goals",
       x = "predictor value (bin mean)", y = "mean Pearson residual")
save_plot(plot_loglinear, "loglinear", width = 10, height = 6)

# Is MarketValue cubic? Two tests with plain (unpenalized) Poisson GLMs on the base predictors:
# - in-sample: likelihood ratio test of adding MarketValue^2 and ^3
# - out of sample: leave one tournament out, the held-out Poisson negative log likelihood (lower =
#     better) and MAE of the linear vs the cubic model. A real nonlinearity should also predict better
#   (MarketValue is team minus opponent, so a cubic, odd in the difference, is a natural shape: e.g.
#   diminishing returns for large gaps)
linear_formula = reformulate(base_predictors, response = "Goals")
cubic_formula  = update(linear_formula, . ~ . + I(MarketValue^2) + I(MarketValue^3))
glm_linear = glm(linear_formula, family = poisson, data = euro)
glm_cubic  = glm(cubic_formula,  family = poisson, data = euro)
cubic_lrt  = anova(glm_linear, glm_cubic, test = "LRT")
print(cubic_lrt)

loto_score = function(formula) {
  map_dfr(unique(euro$Year), \(year) {
    fit_y = glm(formula, family = poisson, data = filter(euro, Year != year))
    test  = filter(euro, Year == year)
    mu    = predict(fit_y, newdata = test, type = "response")
    tibble(Year = year, nll = -sum(dpois(test$Goals, mu, log = TRUE)), abs_err = sum(abs(test$Goals - mu)),
           n = nrow(test))
  }) |>
    summarise(`Poisson NLL (held out)` = sum(nll) / sum(n), `MAE (held out)` = sum(abs_err) / sum(n),
              `Years better` = NA_character_)
}
cubic_table = bind_rows(linear = loto_score(linear_formula), cubic = loto_score(cubic_formula), .id = "Model")
cubic_years = map_dfr(unique(euro$Year), \(year) {
  test = filter(euro, Year == year)
  nll  = \(f) { mu = predict(glm(f, family = poisson, data = filter(euro, Year != year)), newdata = test,
                             type = "response"); -mean(dpois(test$Goals, mu, log = TRUE)) }
  tibble(Year = year, cubic_better = nll(cubic_formula) < nll(linear_formula))
})
cubic_table = cubic_table |>
  mutate(`Years better` = c("--", paste0(sum(cubic_years$cubic_better), "/", nrow(cubic_years))),
         `LRT p-value (in sample)` = c(NA, cubic_lrt[["Pr(>Chi)"]][2]))
print(cubic_table)
save_table(cubic_table, "marketvalue_cubic")

# the two fitted MarketValue curves (others at an evenly matched group game), over the observed range
mv_grid = effect_grid("MarketValue")
plot_cubic = bind_rows(linear = mutate(mv_grid, lambda = predict(glm_linear, newdata = mv_grid, type = "response")),
                       cubic  = mutate(mv_grid, lambda = predict(glm_cubic,  newdata = mv_grid, type = "response")),
                       .id = "model") |>
  ggplot(aes(MarketValue, lambda, color = model)) +
  geom_line(linewidth = 0.9) +
  geom_rug(data = euro, aes(MarketValue), inherit.aes = FALSE, alpha = 0.2, sides = "b") +
  labs(x = "MarketValue (team minus opponent)", y = "expected goals",
       title = "MarketValue: linear vs cubic (unpenalized Poisson GLMs, all 6 tournaments)",
       subtitle = "others held at an evenly matched group game; ticks = observed values")
save_plot(plot_cubic, "marketvalue_cubic", width = 8, height = 5)

# Section 5: Skellam appropriateness----
# Skellam = the difference of two independent Poissons, so it needs the two teams' goals in a match to be
#   independent given lambda1 and lambda2
# - within-match correlation of the two teams' Pearson residuals (as in week 4): 0 under Skellam.
#     > 0: open or cagey games (both over- or under-score together) -> more draws than Skellam predicts
#     < 0: one team's goals come at the other's expense
# - goal_difference: how many matches ended with each goal difference (team 1 minus team 2), against the
#     number Skellam expects (sum over matches of dskellam(d, lambda1, lambda2)). The 0 row is the draws
pairs = fitted |>
  arrange(.row) |>
  group_by(Year, match_id) |>
  summarise(goals1 = first(Goals), goals2 = last(Goals), lambda1 = first(lambda), lambda2 = last(lambda),
            resid1 = first(resid_pearson), resid2 = last(resid_pearson), .groups = "drop")
within_match = cor.test(pairs$resid1, pairs$resid2)
skellam_table = tibble(Check = "within-match correlation of the Pearson residuals",
                       Estimate = unname(within_match$estimate),
                       `95% CI` = sprintf("%.3f to %.3f", within_match$conf.int[1], within_match$conf.int[2]),
                       `p-value` = within_match$p.value, `Skellam says` = "0")
print(skellam_table)
save_table(skellam_table, "within_match")

plot_within_match = ggplot(pairs, aes(resid1, resid2)) +
  geom_hline(yintercept = 0, color = "grey70") +
  geom_vline(xintercept = 0, color = "grey70") +
  geom_jitter(width = 0.05, height = 0.05, alpha = 0.5, color = "#2c7fb8") +
  geom_smooth(method = "lm", formula = y ~ x, se = TRUE, color = "#de2d26") +
  labs(x = "team 1 Pearson residual", y = "team 2 Pearson residual",
       title = "Are the two teams' goals independent? (Skellam assumption)",
       subtitle = sprintf("one point per match; correlation %.3f (p = %.2f)", within_match$estimate,
                          within_match$p.value))
save_plot(plot_within_match, "within_match", width = 6, height = 6)

goal_difference = tibble(d = -4:4) |>
  mutate(Observed = map_int(d, \(x) sum(pairs$goals1 - pairs$goals2 == x)),
         Expected = map_dbl(d, \(x) sum(skellam::dskellam(x, pairs$lambda1, pairs$lambda2)))) |>
  rename(`Goal difference` = d)
print(goal_difference)
save_table(goal_difference, "goal_difference", digits = 1)

# Section 6: Confusion matrix (held-out calls)----
# The calls of pois | macro_f1 | p_draw on the 246 held-out matches (each tournament predicted by the model
#   tuned without it, so this is the honest view). Rows = what it called, columns = what happened;
#   the cell text: the count and the share of that actual outcome (so the diagonal = recall per class)
confusion = wdl |>
  filter(algorithm == "base_pois | macro_f1 | p_draw") |>
  count(called = call, actual, .drop = FALSE) |>
  group_by(actual) |>
  mutate(share = n / sum(n)) |>
  ungroup()
plot_confusion = ggplot(confusion, aes(actual, factor(called, rev(lvls_wdl)), fill = share)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%d\n(%.0f%%)", n, 100 * share)), size = 4.5) +
  scale_fill_gradient(low = "white", high = "#2c7fb8", limits = c(0, 1), guide = "none") +
  labs(x = "actual result", y = "called",
       title = "Held-out calls: pois | macro_f1 | p_draw",
       subtitle = "count (share of that actual result); diagonal = recall of each result") +
  theme_minimal(base_size = 13)
save_plot(plot_confusion, "confusion", width = 6, height = 5)

