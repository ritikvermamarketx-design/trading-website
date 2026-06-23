import backtrader as bt
import math

class PerfectChecklistStrategy(bt.Strategy):
    """
    A mechanical trading strategy based on a 'Perfect Trade Checklist', 
    market structure, momentum, and strict risk management.
    """
    params = (
        ('fast_ema', 20),         # Proxy for short-term market structure
        ('slow_ema', 50),         # Proxy for long-term market structure
        ('rsi_period', 14),       # Proxy for momentum
        ('rsi_bearish', 50),      # Bearish confirmation threshold
        ('atr_period', 14),       # Volatility measure for risk management
        ('risk_per_trade', 0.01), # 1% risk per trade
        ('risk_reward_ratio', 2.0) # 1:2 Risk to Reward
    )

    def __init__(self):
        # 1. Market Structure Indicators
        self.ema_fast = bt.indicators.EMA(period=self.params.fast_ema)
        self.ema_slow = bt.indicators.EMA(period=self.params.slow_ema)
        
        # 2. Momentum & Confirmation Indicators
        self.rsi = bt.indicators.RSI_SMA(period=self.params.rsi_period)
        
        # 3. Volatility / Risk Management Indicators
        self.atr = bt.indicators.ATR(period=self.params.atr_period)
        
        # Keep track of active orders to prevent double entries
        self.order = None

    def log(self, txt, dt=None):
        """Logging function for trade execution"""
        dt = dt or self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()} - {txt}')

    def next(self):
        # Do nothing if an order is pending
        if self.order:
            return

        # Check if we are already in the market
        if not self.position:
            
            # --- THE PERFECT TRADE CHECKLIST ---
            
            # Condition 1: Market Structure (Are we in a downtrend?)
            downtrend = self.ema_fast < self.ema_slow
            
            # Condition 2: Bearish Confirmation / Momentum
            bearish_momentum = self.rsi < self.params.rsi_bearish
            
            # Execute if checklist is perfect
            if downtrend and bearish_momentum:
                self.log('CHECKLIST COMPLETE: High Probability Sell Signal')
                
                # --- RISK MANAGEMENT ---
                
                # Calculate Stop Loss distance using ATR (Volatility)
                sl_distance = self.atr[0] * 1.5 
                stop_loss_price = self.data.close[0] + sl_distance
                
                # Calculate Take Profit using Risk-Reward Ratio
                tp_distance = sl_distance * self.params.risk_reward_ratio
                take_profit_price = self.data.close[0] - tp_distance
                
                # Calculate Position Sizing based on 1% Risk
                account_value = self.broker.get_cash()
                risk_amount = account_value * self.params.risk_per_trade
                
                # Size = Risk Amount / Stop Loss Distance in Points/Pips
                size = math.floor(risk_amount / sl_distance)
                
                if size > 0:
                    self.log(f'Executing SELL. Size: {size}, SL: {stop_loss_price:.5f}, TP: {take_profit_price:.5f}')
                    
                    # Enter the market with a Sell order
                    self.order = self.sell(size=size)
                    
                    # Set up bracket orders for Stop Loss and Take Profit
                    self.sell(size=size, exectype=bt.Order.Stop, price=stop_loss_price, parent=self.order)
                    self.sell(size=size, exectype=bt.Order.Limit, price=take_profit_price, parent=self.order)

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return # Wait for completion

        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(f'BUY EXECUTED: {order.executed.price:.5f}')
            elif order.issell():
                self.log(f'SELL EXECUTED: {order.executed.price:.5f}')
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log('Order Canceled/Margin/Rejected')

        self.order = None # Reset order status

# --- RUNNING THE STRATEGY ---
if __name__ == '__main__':
    cerebro = bt.Cerebro()
    
    # Add Strategy
    cerebro.addstrategy(PerfectChecklistStrategy)
    
    # Load Data (Placeholder: Replace with a CSV of Gold or Forex Data)
    # data = bt.feeds.YahooFinanceCSVData(dataname='gold_data.csv')
    # cerebro.adddata(data)
    
    # Set starting capital
    cerebro.broker.setcash(10000.0)
    
    print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    
    # cerebro.run() # Uncomment this to run the backtest once data is loaded
    
    # print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())
