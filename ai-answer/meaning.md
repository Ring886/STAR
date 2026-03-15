你这个判断很到位： 按你这两个脚本( bash-COFW.sh 和 bash-300W.sh )，目前确实是在跑 testing 。

直接结论

- 你的两个脚本都用了 --mode=test ，会走 main.py 里的 test 分支，不会训练。见 main.py 。
- 控制台看到的 Metric: [NME ..., FR ..., AUC ...] 就是测试结果 ，同时也会写入日志文件 log.txt 。见 tester.py 、 base.py 。
- 结果目录在你传的 --ckpt_dir 下，结构是 ${ckpt_dir}/${data_definition}/${folder}/log/log.txt 。见 alignment.py 。
你现在结果在哪看

- 控制台实时看：测试结束会打印多行 Metric 。
- 文件里看：例如你 COFW 这次结果在
   log.txt
   里面有：
  - NME 0.443380, FR 1.000000, AUC 0.000000
  - 以及后续多组指标。
这些结果“是什么”

- NME ：关键点归一化误差， 越小越好 。
- FR ：失败率， 越小越好 。
- AUC ：误差分布曲线下面积， 越大越好 。
   计算逻辑在 utility.py 。
补充一点：你会看到很多 nan ，这是因为该网络输出有多分支（AAM），只有部分分支配置了评估指标，其他分支打印出来就是 nan ，这是这份实现的正常现象（ metrics 里有 None 的位置）。见 alignment.py 、 utility.py 。

Training / Testing / Evaluation 的区别

- Training ：训练模型，保存权重（如 best_model.pkl 、 last_model.pkl ）。见 trainer.py 。
- Testing ：加载已有模型，在测试集推理并输出 NME/FR/AUC 。见 tester.py 。
- Evaluation ：单独脚本 evaluate.py ，按 metadata 跑评估，默认打印 Final NME 。见 evaluate.py 。
- README 对应命令入口在 README.md 。
是的，你当前脚本就是 testing 阶段 （不是 training）。如果你愿意，我下一步可以直接给你一条“快速筛出最新一次结果”的命令模板（按 COFW/300W 各一条）。

- 另外说明一下：代码索引服务当时未就绪，我是直接按源码文件逐个定位确认的。