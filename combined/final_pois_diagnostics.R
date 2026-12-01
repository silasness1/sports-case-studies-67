# README: diagnostics of the chosen final model, pois | macro_f1 | p_draw (finals$pois)
# - The final model is a lasso Poisson regression of a team's goals in a match, fitted on all 6 tournaments
#     (Section 15 of football_combined_nested_tune.R). Win / draw / loss come from the Skellam distribution
#     of the goal difference, and a draw is called when P(draw) > t
# - This script shows what the model learned and checks its assumptions:
#     1. the effects of the predictors, the predictor correlations, and how stable the lasso's selection is
#     2. variance = mean (equidispersion), the Poisson assumption
#     3. the goal distribution: observed vs expected goal counts (zero inflation)
#     4. Skellam: are the two teams' goals in a match independent?
# - Every section checks the final model on the data it was fitted on (that's the model being diagnosed)
# - Run from the project root. It only loads results (LOAD_ONLY), it never refits the nested tuning
# - Saves to results/combined/plots and results/combined/tables, every name starting with final_pois_

# Section 0: Load----
LOAD_ONLY = TRUE
tryCatch(source("combined/football_combined_nested_tune.R"), finally = rm(LOAD_ONLY))
library(ggplot2)
stopifnot(!is.null(finals$pois)) # fitted by running football_combined_nested_tune.R directly

final     = finals$pois
fit       = final$fit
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

# Section 1: Effects and selection stability----
# - coefficients: the change in log expected goals per sd of the predictor (the recipe standardizes them),
#     holding the others fixed. The lasso sets some to exactly 0: those predictors aren't used
coefficients = tidy(extract_fit_parsnip(fit)) |>
  transmute(Term = term, Coefficient = estimate)
print(coefficients)

# - predictor correlations: with correlated predictors the lasso tends to keep one and drop the others,
#     so a dropped predictor isn't useless: its information may already be in a kept one
#   (GroupStage is left out: it's 0 / 1 and uncorrelated with the others by design)
continuous = setdiff(base_predictors, "GroupStage")
correlations = as_tibble(cor(euro[continuous]), rownames = "Predictor")
print(correlations)
save_table(correlations, "correlations", digits = 2)

# typical: an evenly matched game: every team-minus-opponent difference 0 (GroupStage = 1, a group game;
#   its coefficient is 0, so the stage doesn't change the effects)
typical = euro |> summarise(across(all_of(base_predictors), \(x) 0)) |> mutate(GroupStage = 1)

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

# selection stability: refit the final model (same penalty and mixture) on bootstrap samples of the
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
# - goal_counts: how many team-matches had 0, 1, 2, ... goals, against the
#     expected number (sum over rows of dpois(k, lambda_i)). Too few expected 0s = zero inflation
goal_counts = tibble(Goals = 0:5) |>
  mutate(Observed = map_int(Goals, \(g) if (g < 5) sum(fitted$Goals == g) else sum(fitted$Goals >= 5)),
         Expected = map_dbl(Goals, \(g) if (g < 5) sum(dpois(g, fitted$lambda))
                                        else sum(ppois(4, fitted$lambda, lower.tail = FALSE))),
         Goals    = if_else(Goals == 5, "5+", as.character(Goals)))
print(goal_counts)
save_table(goal_counts, "goal_counts", digits = 1)

# Section 4: Skellam appropriateness----
# Skellam = the difference of two independent Poissons, so it needs the two teams' goals in a match to be
#   independent given lambda1 and lambda2
# - within-match correlation of the two teams' Pearson residuals (as in week 4): 0 under Skellam.
#     > 0: open or cagey games (both over- or under-score together) -> more draws than Skellam predicts
#     < 0: one team's goals come at the other's expense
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
