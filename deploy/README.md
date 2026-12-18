# 打一键部署包（只含 lab）

`lab-bundle/` 是**部署包里的文件模板**，不是运行时代码：
`scripts\win\make-deploy-bundle.ps1` 会把它连同 `microduck_local`、`duck-viewer\out`、
`microduck\policies`、`microduck_rl\...\robot` 一起铺成一个可直接双击的目录，再压成 zip。

```powershell
# 在仓库根目录（microduck-lab）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\win\make-deploy-bundle.ps1
# 常用参数
#   -OutDir D:\dist      zip 输出目录（默认仓库上一级）
#   -SkipBuild           跳过 npm run build，直接用现有 duck-viewer\out
#   -EngineDir <path>    指一份 microduck_rl（默认找仓库旁或 replica 里的那份）
```

产出 `MicroduckLab-一键部署包-<日期>.zip`（约 16 MB），解开是：

```
MicroduckLab\
  安装环境.cmd     第一次：建 .venv 装依赖（Python 3.12）
  启动实验室.cmd   每天：起 8788 并开页面
  停止实验室.cmd
  使用说明.md      给老师看的
  tools\*.ps1      上面两个 cmd 实际调的脚本
  microduck-lab\
    microduck_local\        后端源码（runs 留空）
    duck-viewer\out\        构建好的前端（basePath=/lab）
    microduck\policies\     动作库
    microduck_rl\src\mjlab_microduck\robot\   MJCF 模型与网格
```

目录形状是源码约定决定的，改不动：
`lab/robots.py` 的 `POLICIES_DIR = <repo>/microduck/policies`、
`contract.py` 的 `MICRODUCK_RL_DIR = <repo>/microduck_rl`，
所以 `microduck-lab/` 下必须是这四个平级目录。

**包里没有**：训练台（8094）、`runs` 训练记录、`.venv`、`node_modules`、测试与开发脚本。
