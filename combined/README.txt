FOOTBALL CODE: FILE OVERVIEW AND HOW TO RUN
===========================================

1. The three scripts
--------------------

football_combined_nested_tune.R
    The main script. It cleans the data, runs the nested leave-one-tournament-out
    cross-validation for every model (null, historical, Poisson lasso, random
    forest, xgboost, neural net), scores them, and fits the final models on all
    six tournaments. Every fit is saved as an .rds file in results/combined/.
    This is the only script that fits models, and a full refit takes a long time.

community_plots_result_pres.R
    Makes the comparison results: the draw F1 vs. accuracy Pareto front figure
    and the results / appendix tables (all algorithms, effects of target and
    decision rule, seed noise, tuning grids, ...).

final_pois_diagnostics.R
    Diagnostics of the chosen final model (Poisson lasso, macro F1 target,
    P(draw) > t rule): predictor effects, predictor correlations, lasso
    selection stability, dispersion, goal counts, and the within-match
    independence check behind the Skellam distribution.

How they relate: the last two scripts start by sourcing
football_combined_nested_tune.R with LOAD_ONLY = TRUE. In that mode it only
reads the saved .rds files and never refits. If a saved fit is missing or out
of date, it stops with an error instead of overwriting anything. To refit, run
football_combined_nested_tune.R directly. Its RERUN switches at the top
(Section 0) control which models are refit.

Plots are saved to results/combined/plots/ and tables (LaTeX .tex) to
results/combined/tables/.


2. Folder layout
----------------

If you received this as the submission zip, this layout is already set up:
unzip it and go to step 3. The top folder can have any name:

    sports-case-studies-67/          <- the working directory (see step 3)
        combined/
            football_combined_nested_tune.R
            community_plots_result_pres.R
            final_pois_diagnostics.R
        raw-data/
            EuroTraining.csv
            EuroTest.csv
            Eurodata_with_Age_New.csv
        results/
            combined/
                base_*.rds, cov_*.rds, outer_fits.rds, seed_fits.rds,
                final_fit_*.rds      (the saved fits)
                plots/, tables/      (the scripts' output goes here)
            combined_expanding/
                base_*.rds, outer_fits.rds
                                     (fits for the expanding-window comparison)
        sports-case-studies-67.Rproj

All paths in the scripts are relative to the top folder, for example
"raw-data/EuroTest.csv" and "combined/football_combined_nested_tune.R".

Without the zip, the easiest option is to clone the git repository instead
of building this layout by hand. It already has the folders, the data, the saved fits and the .Rproj file:

    git clone https://github.com/silasness1/sports-case-studies-67.git

(or use "Download ZIP" on the GitHub page and unzip it)

Or, if you are building the layout yourself in RStudio, use File > New Project
> New Directory to make the top folder an R project. Then put combined/,
raw-data/ and results/ inside it.


3. Setup
--------

a) Install R (version 4.1 or newer; the code uses |> and \(x)).

b) Windows only: install Rtools for your R version from
   https://cran.r-project.org/bin/windows/Rtools/
   pak needs it to build nestedtune from GitHub, since nestedtune is not on CRAN.

c) Install the packages (run once, in a fresh R session):

    install.packages("pak", repos = "https://cloud.r-project.org")
    pak::pak("tidymodels/nestedtune")
    pak::pak(c("readr", "dplyr", "tidyr", "purrr", "rsample", "recipes",
               "parsnip", "poissonreg", "workflows", "workflowsets", "tune",
               "dials", "yardstick", "skellam", "xgboost", "glmnet",
               "ranger", "nnet", "mirai", "ggplot2", "stringr", "scales",
               "knitr"))

   This installs about 115 packages (mostly tidymodels dependencies).
   On Windows and macOS CRAN provides pre-built packages, so it usually takes
   a few minutes. On Linux everything is compiled from source, which can take
   30-60 minutes.

   If pak says the system package "pandoc" is missing, you can ignore it:
   pandoc is only needed for R Markdown, not for this code.

   Tested on a clean package library with R 4.6.1 and: tune 2.1.0,
   parsnip 1.6.1, recipes 1.4.0, workflows 1.3.0, glmnet 5.2, ranger 0.18.0,
   xgboost 3.2.1.1, nestedtune 0.0.0.9000 (GitHub). Much newer versions may
   not be able to read the saved fits; if a script fails while loading an
   .rds file, install these versions.

d) Set the working directory to the top folder, the one that CONTAINS
   combined/, raw-data/ and results/. Do not set it to combined/ itself.

    setwd("C:/path/to/sports-case-studies-67")

   Or open the R project (sports-case-studies-67.Rproj from the cloned repo,
   or the one you made yourself) in RStudio. RStudio then sets the working
   directory to the top folder automatically, so setwd() isn't needed.


4. Running
----------

To reproduce the report's figures and tables from the saved fits (about
1-2 minutes in total):

    source("combined/community_plots_result_pres.R")
    source("combined/final_pois_diagnostics.R")

Both scripts need the saved .rds files in results/combined/ and
results/combined_expanding/. Run them in this
order: the first one also creates the plots/ and tables/ folders.

To refit everything from scratch (slow, overwrites results/combined/*.rds):
set every RERUN switch at the top of football_combined_nested_tune.R to TRUE
(or delete the .rds files), keep QUICK = FALSE, and run:

    source("combined/football_combined_nested_tune.R")

Then run the two scripts above.

The report figures are results/combined/plots/pareto_front_draw_f1.png and
results/combined/plots/final_pois_selection_stability.png.
