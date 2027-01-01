# Examples

## Introductory examples

![](thumbnails/forecasting_univariate.png)

Univariate forecasting

Forecast weekly BART ridership with a random-walk local level, Fourier seasonality, and a Student-t likelihood fit with SVI, then evaluate the model with rolling-origin backtesting.

![](thumbnails/inference_methods_comparison.png)

Comparing inference methods: NUTS, SVI, Pathfinder, and MCLMC

Fit the same weekly BART ridership model with NUTS, SVI, Pathfinder, and MCLMC without touching the model code, and compare their forecasts with CRPS.

![](thumbnails/model_stacking.png)

Model Stacking

Combine four models of weekly BART ridership into one forecast distribution with stacking weights learned from backtests, by CRPS and by log score, and run a backtest that reuses MCMC fits between windows.

![](thumbnails/hierarchical_forecasting_1.png)

Hierarchical forecasting I

Forecast hourly BART arrivals across 50 origin stations to a fixed destination with a hierarchical model that pools information across series, fit with SVI.

![](thumbnails/hierarchical_forecasting_2.png)

Hierarchical forecasting II

Scale the hierarchical model to the full 50 by 50 origin-destination panel of hourly BART ridership, forecasting all 2,500 series jointly with SVI.

## Classical time series models

![](thumbnails/exponential_smoothing_state_space.png)

Exponential Smoothing in State Space Form

Write seasonal damped-trend exponential smoothing in innovations state space form so forecast uncertainty is propagated correctly, and fit it with Hamiltonian Monte Carlo.

![](thumbnails/arma.png)

ARMA(1,1) Model

Simulate an ARMA(1,1) process, recover its parameters with NUTS, and evaluate the forecasts with expanding-window cross-validation.

![](thumbnails/var.png)

Vector Autoregression (VAR)

Fit a Bayesian VAR(2) to US macroeconomic growth rates with NUTS, forecast 30 quarters ahead, compute impulse response functions, and compare a weakly informative prior with Minnesota shrinkage.

## Retail and intermittent demand

![](thumbnails/croston.png)

Croston's Method for Intermittent Demand

Bayesian Croston method for intermittent demand, with masked exponential smoothing of demand sizes and intervals, NUTS inference, and one-step-ahead cross-validation.

![](thumbnails/tsb.png)

TSB Method for Intermittent Demand

Bayesian TSB method for intermittent demand: masked exponential smoothing of demand sizes and a per-period demand probability, so the forecast decays during zero-runs where Croston's stays frozen. NUTS inference and one-step-ahead cross-validation.

![](thumbnails/availability_tsb.png)

TSB with Availability Constraints for Intermittent Demand

Availability-aware TSB method for intermittent demand. Gating the demand-probability update with a stock availability mask separates true demand from stock-outs, with SVI on a 1,000-series panel and full-availability scenario forecasts.

![](thumbnails/censored_demand.png)

Demand Forecasting with Censored Likelihood

Demand forecasting when observed sales are censored by stockouts and a capacity cap. An AR(2) model with weekly seasonality whose likelihood mixes the Normal density below the cap with the survival mass at it, fit with NUTS and compared against a naive Normal model on recovering true demand.

![](thumbnails/fresh_retail_stockout.png)

Forecasting retail demand under stockouts

Forecast 1,000 daily store-product demand series from FreshRetailNet-50K with a damped-trend panel model, store-pooled promotion effects, a launch indicator, and a floored saturating availability factor that handles noisy stockout labels, fit with SVI and a custom optax optimizer, ending with a full-availability counterfactual forecast of uncensored demand for planning.

![](thumbnails/m5_forecasting.png)

M5 forecasting: top-down, bottom-up and middle-out

Port the three models of the Pyro M5 starter kit (top-down, bottom-up and middle-out) to the full M5 Walmart data, fit them with SVI, backtest them at the twelve hierarchy levels with a weighted scaled CRPS and compare their fitting times.

![](thumbnails/m5_hierarchical_state_space.png)

M5 forecasting II: a hierarchical count state space model

A hierarchical negative binomial state space model of all 30,490 M5 series, trained with minibatch SVI and scored at the twelve hierarchy levels with a weighted scaled CRPS against the Pyro starter kit baseline.

## Macroeconomics

![](thumbnails/trend_inflation.png)

Trend inflation from four US price measures with stochastic volatility

Estimate US trend inflation from CPI, core CPI, PCE and core PCE with a common random-walk trend, a common transitory shock and stochastic volatility, forecast core PCE eight quarters ahead and backtest a model ladder against the Atkeson and Ohanian benchmark.

![](thumbnails/related_time_series.png)

Forecasting related time series

Reimplement the related time series model of Müller and Watson on monthly employment growth in the 50 US states and DC as a Bayesian workflow, from an OLS AR(12) to hierarchical priors, Student-t innovations, additive outliers and stochastic volatility, with a pseudo-out-of-sample evaluation at horizons of one, three and six months.

## Advanced models and extensions

![](thumbnails/electricity_forecast.png)

Electricity demand forecasting

Forecast hourly electricity demand in Victoria, Australia with a varying-coefficient temperature effect built from a Hilbert space Gaussian process, hour-of-day and day-of-week seasonality, and a Student-t likelihood fit with SVI.

![](thumbnails/electricity_forecast_calibration.png)

Electricity demand forecasting: prior calibration

Calibrate the priors of the electricity demand model against domain knowledge about the temperature effect, iterating with prior predictive checks before refitting.

![](thumbnails/kernel_time_varying_regression.png)

Kernel-based time-varying regression (KTR)

Port the kernel-based time-varying regression (KTR) model of Uber Orbit to a modular NumPyro model, elicit its priors with PreliZ, fit it with NUTS, reproduce the coefficient curves of the Orbit tutorial and score the forecast with CRPS and coverage.

## Dynestyx integration

![](thumbnails/dynestyx_getting_started.png)

Getting Started with `dynestyx` State Space Models

Write dynestyx state space models with the state_space building block, integrate a local level out with a Kalman filter, export the in-sample predictive with to_datatree, sample the level explicitly for Student-T noise, fit through a gap of missing observations, write ARMA(1,1) as a state space model, and resume a forecast from the filtered state of a fit.

![](thumbnails/dynestyx_integration.png)

State Space Models with `dynestyx` and `numpyro_forecast`

Write a dynestyx state space model as a plain numpyro_forecast model, choose the inference strategy with a dynestyx handler (Kalman smoother or explicit latent path), and reuse the forecasting, in-sample and backtesting workflow of the package unchanged.

![](thumbnails/dynestyx_unobserved_components.png)

Unobserved components and the business cycle

Port the statsmodels example on detrending and the business cycle of Harvey and Jaeger to NumPyro. A local linear trend, a damped stochastic cycle and an irregular component in state space form, with the Kalman filter of dynestyx through the state_space building block. Priors from PreliZ, MCLMC sampling with BlackRo, the maximum likelihood estimates of statsmodels on every posterior plot, and a forecast of the 12 quarters after the sample.
