import requests
import time

url = "http://192.168.1.7:81/stream"

def test_connection():
    print(f"Testing connection to {url}...")
    try:
        start_time = time.time()
        # Try with a larger timeout and stream=True
        response = requests.get(url, stream=True, timeout=15)
        print(f"Response status: {response.status_code}")
        print(f"Response headers: {response.headers}")
        
        if response.status_code == 200:
            print("Successfully connected! Reading first 1024 bytes...")
            count = 0
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    print(f"Received chunk of size {len(chunk)}")
                    count += 1
                    if count >= 3:
                        break
            print("Successfully received data chunks.")
        else:
            print(f"Failed with status code: {response.status_code}")
            
    except requests.exceptions.Timeout:
        print("Error: Connection timed out.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_connection()
