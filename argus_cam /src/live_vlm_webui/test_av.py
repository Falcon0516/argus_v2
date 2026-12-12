import av
import sys
import threading
import time

def worker(url, name):
    try:
        print(f"{name} opening {url}")
        container = av.open(url, options={'rtsp_transport': 'tcp'})
        print(f"{name} opened!")
        container.close()
    except Exception as e:
        print(f"{name} Error: {e}")

t1 = threading.Thread(target=worker, args=("http://192.168.0.205:8081", "Thread 1"))
t2 = threading.Thread(target=worker, args=("http://192.168.0.205:8081", "Thread 2"))

t1.start()
time.sleep(1)
t2.start()

t1.join()
t2.join()
print("Done")
