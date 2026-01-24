import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
tickers = ['MSFT' , 'TCS.NS' , 'TSLA' , 'RACE','MRF.NS' ]
data_ticker = pd.DataFrame()
for tickee in tickers:
    data_ticker[tickee] = yf.download(tickee , start = '2015-1-1')['Close']
print(data_ticker)
data_ticker.head(10)
#Log Rate of return Calculation:
log_returns = np.log(data_ticker / data_ticker.shift(1)).dropna()
log_returns
print('\nlog Returns Shape :' , log_returns.shape)
print(log_returns.head(10))
log_returns.mean()[['MSFT' , 'MRF.NS','TSLA','TCS.NS','RACE']]
Avg_annual_return = log_returns.mean()*250

Covariance_of_stocks = log_returns.cov()

Annual_covariance = Covariance_of_stocks*250
 
Number_of_Assets = len(tickers)
Avg_annual_return
Covariance_of_stocks
Annual_covariance
print(Number_of_Assets)
num_portfolios = 20000 # it defines the scale(20000 times) of the simulation...
num_assets = len(tickers)
all_weights = np.zeros((num_portfolios , num_assets))#This function creates a NumPy array filled entirely with the number zero.
portfolio_returns = np.zeros(num_portfolios)
portfolio_volatility = np.zeros(num_portfolios)
sharpe_ratios = np.zeros(num_portfolios)
# this is basically CORE OF MONTE CARLO SIMULATION
risk_free_rate = 0.02 #a commonly used proxy for the risk free rate
#RISK FREE RATE is the return you could earn risk-free!!
for i in range(num_portfolios):
    weights = np.random.random(num_assets)
    weights = weights / np.sum(weights) # the sum must equal to 1( 100% of the portfolio)
#the above line of code normalises weights such that weights of the five entered stocks 
#equals to 1 as raw random numbers dont add upto 100% that is why this line of code is used 
#to normalise the weights
#The result (port_return) is the expected annual return for this specific random portfolio with new genreated weigths of the stocks
    port_returns = np.sum(weights * Avg_annual_return)
    port_volatility = np.sqrt(weights.T @ Annual_covariance @weights)
#port_volatility-->calculates portfolio's total risk (volatility or std.devition)
#@-->numpy operator for matrix multiplication
#The calculation is: (Weights Vector Transposed) × (Covariance Matrix) × (Weights Vector).
#This triple matrix multiplication aggregates the risk contribution of every stock's variance and every single covariance pair (Cov 
#i,j
 #) into a single number called the Portfolio Variance
    sharpe = (port_returns - risk_free_rate) / port_volatility
    all_weights[i,:] = weights
    portfolio_returns[i] = port_returns
    portfolio_volatility[i] = port_volatility
    sharpe_ratios[i] = sharpe
    portfolios_results = {
    "Return" : portfolio_returns,
    "Volatility" : portfolio_volatility,
    "Sharpe" : sharpe_ratios
}
for j , ticker in enumerate(tickers):
    portfolios_results[ticker + 'Weights'] = all_weights[:,j]
results_df = pd.DataFrame(portfolios_results)
print(results_df)
# Assuming ann_rets, ann_cov_matrix, and risk_free_rate are available from Phase 1

def portfolio_volatility(weights, ann_cov_matrix):
    """Calculates Portfolio Volatility (Risk)."""
    # Formula: sqrt(w^T * Sigma * w)
    return np.sqrt(weights.T @ ann_cov_matrix @ weights)

def portfolio_return(weights, ann_rets):
    """Calculates Portfolio Return."""
    # Formula: w^T * mu
    return np.sum(weights * ann_rets)

def negative_sharpe_ratio(weights, ann_rets, ann_cov_matrix, risk_free_rate=0.02):
    """
    Objective Function: Returns the NEGATIVE Sharpe Ratio.
    SciPy minimizes this value, which maximizes the Sharpe Ratio.
    """
    p_ret = portfolio_return(weights, ann_rets)
    p_vol = portfolio_volatility(weights, ann_cov_matrix)
    sharpe = (p_ret - risk_free_rate) / p_vol
    return -sharpe # Return the negative value
# 1. Define bounds (No shorting: 0% to 100% for each asset)
bounds = tuple((0, 1) for asset in range(num_assets))

# 2. Define constraints (Weights must sum to 1)
# 'type': 'eq' means equality (must equal zero)
# The function returns the sum of weights minus 1.0 (must equal zero for constraint to hold)
constraints = ({'type': 'eq', 'fun': lambda weights: np.sum(weights) - 1})

# Initial guess for the optimizer (Equal weights is a safe start)
initial_weights = np.array(num_assets * [1./num_assets,])
# Max Sharpe Ratio Optimization
opt_sharpe = minimize(
    negative_sharpe_ratio,               # The function we want to minimize
    initial_weights,                     # Starting point for the optimization
    args=(Avg_annual_return, Covariance_of_stocks ),     # Extra arguments needed by the function
    method='SLSQP',                      # Sequential Least Squares Programming (good for this type of problem)
    bounds=bounds,                       # The bounds defined above
    constraints=constraints              # The constraints defined above
)

# Extract the optimal weights
max_sharpe_weights = opt_sharpe.x
# Max Sharpe Ratio Optimization
opt_sharpe = minimize(
    negative_sharpe_ratio,               # The function we want to minimize
    initial_weights,                     # Starting point for the optimization
    args=(Avg_annual_return, Covariance_of_stocks ),     # Extra arguments needed by the function
    method='SLSQP',                      # Sequential Least Squares Programming (good for this type of problem)
    bounds=bounds,                       # The bounds defined above
    constraints=constraints              # The constraints defined above
)

# Extract the optimal weights
max_sharpe_weights = opt_sharpe.x
# Min Volatility Optimization
opt_vol = minimize(
    portfolio_volatility,
    initial_weights,
    args=(Covariance_of_stocks,),
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)

# Extract the optimal weights
min_vol_weights = opt_vol.x
# Calculate Max Sharpe Metrics
max_sharpe_ret = portfolio_return(max_sharpe_weights,Avg_annual_return)
max_sharpe_vol = portfolio_volatility(max_sharpe_weights,Covariance_of_stocks)
max_sharpe_sharpe = (max_sharpe_ret - risk_free_rate) / max_sharpe_vol

# Calculate Min Volatility Metrics
min_vol_ret = portfolio_return(min_vol_weights,Avg_annual_return )
min_vol_vol = portfolio_volatility(min_vol_weights, Covariance_of_stocks)
min_vol_sharpe = (min_vol_ret - risk_free_rate) / min_vol_vol
# 1. Create the scatter plot of all Monte Carlo portfolios
plt.figure(figsize=(12, 8))
plt.scatter(
    results_df['Volatility'], 
    results_df['Return'], 
    c=results_df['Sharpe'], # Color the points by their Sharpe Ratio
    cmap='viridis', 
    marker='o'
)
plt.colorbar(label='Sharpe Ratio')

# 2. Plot the Max Sharpe Portfolio (The best point)
plt.scatter(
    max_sharpe_vol, 
    max_sharpe_ret, 
    marker='*', 
    color='red', 
    s=500, 
    label=f'Max Sharpe Portfolio (SR={max_sharpe_sharpe:.2f})'
)

# 3. Plot the Minimum Volatility Portfolio
plt.scatter(
    min_vol_vol, 
    min_vol_ret, 
    marker='*', 
    color='blue', 
    s=500, 
    label=f'Min Vol Portfolio (Vol={min_vol_vol:.2f})'
)

# 4. Add Labels and Title
plt.title('Markowitz Efficient Frontier & Monte Carlo Simulation')
plt.xlabel('Portfolio Volatility (Risk)')
plt.ylabel('Portfolio Return (Expected)')
plt.legend(labelspacing=0.8)
plt.grid(True)
plt.show()
print("\n" + "="*50)
print("MAX SHARPE RATIO PORTFOLIO (Best Risk-Adjusted Return)")
print("="*50)
print(f"Expected Annual Return: {max_sharpe_ret*100:.2f}%")
print(f"Annual Volatility (Risk): {max_sharpe_vol*100:.2f}%")
print(f"Sharpe Ratio: {max_sharpe_sharpe:.2f}")

# Display the optimal weights
max_sharpe_allocations = pd.Series(max_sharpe_weights, index=tickers)
print("\nOptimal Allocations:")
print(max_sharpe_allocations.apply(lambda x: f"{x*100:.2f}%")) # Format as percentage

# ... Repeat printout for MIN VOLATILITY PORTFOL