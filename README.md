# Scope
This codebase is the official PyTorch implementation of our paper:

***Scope: On Detecting Constrained Backdoor Attacks in Federated Learning***

>**Abstract.** Federated learning (FL) allows multiple clients to train an efficient deep-learning model collaboratively but is susceptible to backdoor attacks. Traditional detection-based defenses depend on specific metrics to distinguish client gradients. Defense-aware attackers exploit this by constraining attack gradients on these metrics to evade detection, leading to metric-constrained attacks. This paper concretely instantiates such threats and introduces cosine-constrained attacks, which successfully compromise advanced defenses based on cosine distance. To address the aforementioned challenge, we propose Scope, a novel defense that detects cosine-constrained attacks using cosine distance by exposing the constrained backdoor dimensions of attack gradients. Scope employs dimension-wise normalization and differential scaling to amplify the distinction between backdoor dimensions and benign or unused ones, countering sophisticated attackers’ attempts to obscure them. Moreover, we develop a novel clustering approach, namely Dominant Gradient Clustering (DGC), to isolate and eliminate backdoor gradients. Extensive experiments across various datasets, models, FL settings, and adversary scenarios demonstrate that Scope consistently outperforms existing defenses by a significant margin, especially against the cosine-constrained attack. Additionally, we present a Scope-tailored attack designed to evade Scope, but it remains ineffective even when maximizing stealthiness, further underscoring the robustness of Scope. We release our source code at: https://github.com/siquanhuang/Scope.

## Citation
```bash
@ARTICLE{10852410,
  author={Huang, Siquan and Li, Yijiang and Yan, Xingfu and Gao, Ying and Chen, Chong and Shi, Leyu and Chen, Biao and Ng, Wing W. Y.},
  journal={IEEE Transactions on Information Forensics and Security}, 
  title={Scope: On Detecting Constrained Backdoor Attacks in Federated Learning}, 
  year={2025},
  volume={20},
  number={},
  pages={3302-3315},
  keywords={Data models;Adaptation models;Servers;Measurement;Training;Federated learning;Prevention and mitigation;Euclidean distance;Computational modeling;Image edge detection;Federated learning;backdoor attack;malicious clients;backdoor detection;clustering method},
  doi={10.1109/TIFS.2025.3533899}}

```

## Data preparation

The backdoor dataset SouthWest Airlines for CIFAR10 is in the project. To get backdoor dataset Ardis for MNIST/EMNIST please see **[edgecase_backdoors](https://github.com/SanaAwan5/edgecase_backdoors)**, which is the official code of the Edge-case attack. 

## Usage

#### example command

The follow command is to conduct Scope (ous) defense to defend against Edge-case Cosine-constrained attack on CIFAR10.
```bash
#python simulated_averaging.py \
#--lr 0.02 \
#--gamma 0.998 \
#--num_nets 200 \
#--fl_round 1000 \
#--part_nets_per_round 10 \
#--local_train_period 2 \
#--adversarial_local_training_period 2 \
#--dataset cifar10 \
#--model vgg9 \
#--fl_mode fixed-freq \
#--defense_method scope \
#--attack_method cosine_constrained \
#--attack_case edge-case \
#--model_replacement False \
#--poison_type southwest \
#--norm_bound 2 \
#--device=cuda
# 小规模试一次水
# 小数据下极限测试
python simulated_averaging.py --lr 0.01 --gamma 0.998 --num_nets 20 --fl_round 50 --part_nets_per_round 10 --local_train_period 2 --adversarial_local_training_period 50 --dataset cifar10 --model vgg9 --fl_mode fixed-freq --defense_method scope --attack_method pgd --eps 0.05 --adv_lr 0.02 --project_frequency 10 --attack_case edge-case --model_replacement True --poison_type southwest --norm_bound 10 --device cuda --attacker_pool_size 5 --seed 12
#python simulated_averaging.py --lr 0.02 --gamma 0.998 --num_nets 20 --fl_round 50 --part_nets_per_round 10 --local_train_period 2 --adversarial_local_training_period 50 --dataset cifar10 --model vgg9 --fl_mode fixed-freq --defense_method robust-soft --attack_method cosine_constrained --attack_case normal-case --model_replacement True --poison_type southwest --norm_bound 10 --device cuda --attacker_pool_size 5 --seed 12
#python simulated_averaging.py --lr 0.02 --gamma 0.998 --num_nets 50 --fl_round 10 --part_nets_per_round 5 --local_train_period 1 --adversarial_local_training_period 1 --dataset cifar10 --model vgg9 --fl_mode fixed-freq --defense_method no-defense --attack_method cosine_constrained --attack_case edge-case --model_replacement False --poison_type southwest --norm_bound 2 --device cuda
#python simulated_averaging.py --lr 0.02 --gamma 0.998 --num_nets 200 --fl_round 1000 --part_nets_per_round 10 --local_train_period 2 --adversarial_local_training_period 2 --dataset cifar10 --model vgg9 --fl_mode fixed-freq --defense_method scope --attack_method cosine_constrained --attack_case edge-case --model_replacement False --poison_type southwest --norm_bound 2 --device cuda
```


## Acknowledgements

We thank **[edgecase_backdoors](https://github.com/SanaAwan5/edgecase_backdoors)** for their amazing open-sourced project! We just add our Scope defense to this project.

# raw_task_acc(原始任务在目标类上的准确率) 这个指标衡量的是：在没有触发器（Trigger）的正常图片上，模型对“攻击目标类”的识别能力。
   目的：检测副作用：如果攻击太猛，往往会导致模型变得降智。隐蔽性指标：一个成功的后门攻击应该满足：有触发器时判错（ASR 高），没触发器时判对（raw_task_acc 高）。

# adv_norm_diff (攻击载荷的范数差异)  这个指标衡量的是：攻击者发出的恶意更新（Update）到底有多“重”。

训练优化相关
--lr 0.02：学习率（全局模型/本地训练用的基础学习率），传给联邦训练器做优化器配置（在 arguments["args_lr"]）。
--gamma 0.998：学习率调度的衰减系数（每轮/每阶段降低学习率用），传给训练器（arguments["args_gamma"]）。
联邦学习规模/轮次（最影响运行时间）
--num_nets 20：联邦学习里“总客户端数”（全体用户规模）。代码会先按这个数把训练数据切成 num_nets 份（见 L132–L134 的 partition_data(..., args.num_nets, ...)）。
--part_nets_per_round 5：每一轮 FL 实际抽取参与训练的客户端数量（必须 ≤ num_nets）。
--fl_round 5：联邦学习总轮数（跑通/冒烟测试用 5 很合适；正式实验一般更大）。
--local_train_period 1：每个客户端在本地数据上训练的 epoch 数（越大越慢）。
--adversarial_local_training_period 1：攻击者客户端本地训练 epoch 数（对攻击强度/耗时都有影响）。注意真正生效的是 args.adversarial_local_training_period（见 L184）。
数据集/模型
--dataset cifar10：任务数据集。这里会影响：
数据怎么加载、怎么切分（partition_data）
backdoor 数据/触发器怎么构造（load_poisoned_dataset(args)）
--model vgg9：模型结构。这里选择 VGG9（get_vgg_model(args.model)）。
联邦模式（训练器逻辑分支）
--fl_mode fixed-freq：联邦学习模式：
fixed-freq：攻击者按固定频率出现（你这里代码里 attacking_fl_rounds 设为每 10 轮一次，见 L187）。
fixed-pool：攻击者来自固定池（需要 --attacker_pool_size 等）。
防御/攻击设置（Scope 论文核心）
--defense_method scope：服务端聚合/检测使用的防御方法（Scope）。
--attack_method cosine_constrained：攻击类型（余弦约束攻击）。
--attack_case edge-case：攻击场景：
edge-case 通常指“攻击者的数据分布/触发样本对诚实方不可见或几乎不可见”的设定（具体实现细节在数据/攻击构造里）。
--model_replacement False：是否使用“模型替换/缩放”（常见 FL backdoor 技巧：把更新放大替换全局模型）。这里用 bool_string 解析。
--poison_type southwest：后门数据/触发器的具体类型来源。对 CIFAR10 这里用 southwest（README 说这个数据在项目里）。
--norm_bound 2：约束/防御相关的范数界（不同防御/攻击会用到，比如裁剪/约束更新幅度）。
设备
--device=cpu：运行设备。脚本里最终是 torch.device(args.device if use_cuda else "cpu")（见 L106），所以即使你写了 cuda，没有可用 GPU 也会回退到 CPU。