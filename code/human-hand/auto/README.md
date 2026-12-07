# 自动录制转换

`scan.py` 查看新录制缺少的关键点、校准、转换或报告；`driver.py` 可由 cron 定期运行，按顺序完成这些步骤并避免并发重复执行。

启动：`python auto/driver.py --data D --kp K --sim S --shadow SH --calib_dir C --python python --report R --gpus 3,4,5`。
状态写入 `R/status.json`，需人工处理的问题追加到 `R/alerts.txt`。
