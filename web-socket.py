import websocket
import json

def on_message(ws, message):
    data = json.loads(message)
    
    price = float(data['p'])
    quantity = float(data['q'])
    
    print(f"BTC --- Price: ${price:,.2f} | Quantity: {quantity}")

def on_error(ws, error):
    print(f"Error occurred: {error}")

def on_close(ws, close_status_code, close_msg):
    print("WebSocket Connection Closed.")

def on_open(ws):
    print("Connected to Binance WebSocket! Streaming Live Trades...")

if __name__ == "__main__":
    socket_url = "wss://stream.binance.com:9443/ws/btcusdt@trade"
    
    ws = websocket.WebSocketApp(
        socket_url,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close
    )
    
    ws.run_forever()