import time
import tracemalloc
import pandas as pd

def run_with_profile(func, *args, **kwargs):
    # start memory and time tracking
    tracemalloc.start()
    start_time = time.time()
    
    # run the job
    result = func(*args, **kwargs)
    
    # stop tracking
    end_time = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    elapsed = end_time - start_time
    peak_mb = peak / 1e6
    
    # create a small summary table
    summary = pd.DataFrame({
        "Function": [func.__name__],
        "Time (s)": [elapsed],
        "Peak Memory (MB)": [peak_mb]
    })
    
    return result, summary
