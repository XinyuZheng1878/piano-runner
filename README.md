# piano-runner

私有仓库，作为 Mac 和学院训练服务器之间的“信箱”：
- Mac 端把代码放进 `code/`、把任务放进 `jobs/<id>/run.sh` 并推送；
- 服务器上的 `runner.sh`（tmux 里常驻）每分钟拉取一次，启动新任务，把状态和日志尾部写回 `results/<id>/` 并推送；
- 停止任务：推送一个空文件 `jobs/<id>/kill`。

访问令牌只存在服务器的 `$W/.runner_token`，不进仓库。仓库必须保持私有。
