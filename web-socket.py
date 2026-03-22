import websocket
import json

# This function runs every time Binance pushes new data to us
def on_message(ws, message):
    data = json.loads(message)
    
    # 'p' stands for price, 'q' stands for quantity in the Binance Trade payload
    price = float(data['p'])
    quantity = float(data['q'])
    
    print(f"BTC Trade Executed -> Price: ${price:,.2f} | Quantity: {quantity}")

def on_error(ws, error):
    print(f"Error occurred: {error}")

def on_close(ws, close_status_code, close_msg):
    print("### WebSocket Connection Closed ###")

def on_open(ws):
    print("### Connected to Binance WebSocket! Streaming Live Trades... ###")

if __name__ == "__main__":
    # The WebSocket endpoint for live trades on the BTC/USDT pair
    socket_url = "wss://stream.binance.com:9443/ws/btcusdt@trade"
    
    # Initialize the WebSocket app
    ws = websocket.WebSocketApp(
        socket_url,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close
    )
    
    # Run the connection forever (Press Ctrl+C to stop it)
    ws.run_forever()