# AGENTS.md — CATLASS

> **CA**NN **T**emplates for **L**inear **A**lgebra **S**ubroutine**s**

CATLASS，提供高性能矩阵乘类算子基础模板与示例。

## Available Skills

| Skill                           | Description                                                                                               | Location                                        |
| ------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `catlass-ascend950-migration`   | 将 CATLASS 算子从 Atlas A2系列产品、Atlas A3系列产品（2201）迁移到 Ascend 950（3510）。                   | `.agents/skills/catlass-ascend950-migration/`   |
| `catlass-example-to-pytest`     | 将 numbered CATLASS examples 接入 tests/optest 测试框架。                                                 | `.agents/skills/catlass-example-to-pytest/`     |
| `catlass-example-to-torch-intf` | 将 catlass 示例迁移为 PyTorch extension 接口。                                                            | `.agents/skills/catlass-example-to-torch-intf/` |
| `catlass-tile-level-ut`         | 为 Gemm/Tile 拷贝组件（CopyGmToL1 等及 TLA 变体）编写单元测试。                                           | `.agents/skills/catlass-tile-level-ut/`         |
| `catlass-docs-review`           | 审查文档语言与用词问题（术语、错别字、模糊量化、规格来源、数值单位），改文档后触发。                      | `.agents/skills/catlass-docs-review/`           |
| `catlass-docs-translation`      | 改动文档后按本次 Git diff 翻译对应的英文文档。                                                            | `.agents/skills/catlass-docs-translation/`      |
| `catlass-docs-consistency`      | 检测文档与代码一致性：静态检查构建目标、运行参数、路径、include 与 API 符号，也可按代际上板执行文档命令。 | `.agents/skills/catlass-docs-consistency/`      |

## 文档改动后的语言审查

新增、修改或删除任意 `*.md` 后，提交前调用 `catlass-docs-review` skill 逐项检查并修复，再进入英文同步。

- 审查范围限定为改动 hunk 及受其直接影响的同文档内容，不做无关润色。
- 该 skill 只处理固定规则无法覆盖的语言与用词问题；行尾空白、文件末尾换行等格式问题交给仓库 `pre-commit` 静态检查，相对链接与锚点交给 `scripts/check_md_links.py`。
- 新增易错项同步补入该 skill 的审查清单。

## 文档改动后的英文同步

修改 `docs/zh/**` 下的 Markdown 后，提交前调用 `catlass-docs-translation` skill，用 `git diff` 取得本次改动，按 skill 的块粒度翻译对应的英文文档，并与中文改动放在同一分支、同一 PR 中提交。

- 无对应英文改动即无需同步；有改动而未同步，不得提交。
- 配对关系由 skill 按仓库约定判定（`docs/zh/**` ↔ `docs/en/**`，非标准布局查同目录配对文件），不另建映射表。
- 英文块须完整承载中文块的句子、列表项、表格行列、图注、代码行，不得删减或概括。
- 链接与锚点须指向英文目标：`docs/zh/**` → `docs/en/**`，`name.md` → `name_en.md`，`README.md` → `README_en.md`，中文标题锚点换成对应英文标题锚点；外部页面有英文版时改用英文版，没有则保留原链接，不得臆造。
- 新增、重命名或删除中文文档时，同步英文文件及英文索引（`docs/en/README.md`、`README_en.md` 等目录或章节列表）中的对应条目。

## 文档术语与写作规范

产品与项目名保持原样，API、路径、命令、标识符不翻译改写，英文沿用同一篇及相邻文档的既有表达并保留原有结构；完整规则与易错项清单见 [`catlass-docs-review`](.agents/skills/catlass-docs-review/SKILL.md) 的审查清单。改动文档时按该清单逐项检查。

## 改动范围与批量刷新

批量刷新（全仓格式整理、术语批量替换、文档审查整改等）只处理本次改动（工作区 diff 或 PR）涉及的文件，不得顺带修改其他文件；`pre-commit` 自动修复也只作用于这些文件。检查中发现其他文件的问题时，只记录并报告，不在本次改动中修复。

## 贡献须知

为CATLASS进行贡献时，必须阅读[贡献指南](CONTRIBUTING.md)中的指导说明，如Issue规范及欢迎贡献的代码范围。禁止进行违反贡献指南的操作，如不按照模板提出Issue，或对当前不接受贡献的代码段进行修改。

提交 Issue 与 PR 前，须先读取 `.gitcode/ISSUE_TEMPLATE/` 下对应模板与 `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`，按模板逐字段填写并核对；自查标准是“是否符合模板”，而不是“内容是否与草稿一致”。通过 API 直接提交的同样适用。

## 目录快速导航及子项目清单

### CATLASS C++

- 源码：`include/catlass/`（Kernel / Block / Tile 模板），`include/tla/`（TLA 基础类型与 Layout）。
- 使用示例：`examples/`（编号算子样例，按 `${id}_${op_name}` 命名）。
- 测试用例：
  - 全量入口：`tests/run_all_test.sh [2201|3510]`（按代际依次执行下述检查）。
  - 单元测试（UT）：`tests/unittest/`（Tile 层与组件，`bash tests/run_unittest.sh`）。
  - 编译检查：`tests/test_compile.sh`，含 `tests/self_contained_includes/` 自包含头文件检查与非 3510 代际的 `mssanitizer` 检查。
  - 样例运行：`tests/test_example.py`（pytest，`python3 -m pytest tests/test_example.py -v`）。
  - Python extension：`tests/test_python_extension.py`（`bash tests/run_python_extension.sh`；仅 2201）。
  - Torch library：`tests/test_torch_lib.py`（`bash tests/run_python_extension.sh`；仅 2201）。
  - 算子级测试框架（optest）：`tests/optest/`（样例接入 `torch.ops.catlass.*`，`bash tests/run_optest.sh`）。
- 文档：`docs/zh/`（开发实践、模块设计、API 参考）。

### CATLASS Python

- 源码：`python/tla_dsl/`（`catlass/` 前端与 TLA Dialect，`csrc/` 为 MLIR/C++ 实现）。
- 使用示例：`examples/python/tla_dsl/`（`tla/kernel/` 算子样例、`dsl_tutorials/` 教学示例、`experimental/` 实验样例）。
- 测试用例：
  - 前端到 TLA Dialect：`python/tla_dsl/tests/frontend/`（pytest，`pytest python/tla_dsl/tests/`）。
  - TLA Dialect 到 HIVM：`python/tla_dsl/tests/lit/`（lit，构建后运行 `ninja check-tla-lit`）。
  - 单个 TLA Op 整体功能：`python/tla_dsl/tests/end_to_end/`（pytest）。
  - 运行时：`python/tla_dsl/tests/runtime/`（pytest）。
  - 样例 shape 约束：`tests/python/test_basic_mixed_shape_constraints.py`（pytest，依赖 `catlass.tla` 与 `torch_npu`）。
  - 端到端样例回归：`tests/dsl_battery/`（真实 NPU，`bash tests/run_dsl_test.sh`）。
- 文档：`python/tla_dsl/docs/`（中英文文档：框架开发指南、API 参考）。

### CATLASS cppgen

- 源码：`python/catlass_cppgen/`。
- 测试用例：`python/catlass_cppgen/tests/`（`bash tests/run_cppgen.sh`）；layout 用例：`tests/python/test_layout_one_shot_shapes.py`（pytest）。
- 文档：`python/catlass_cppgen/docs/`。
- 本子项目当前为低优先级维护：非必要修改会被直接关闭，确需修改时须先参加双周 SIG 会议讨论，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

### mstuner_CATLASS

- 源码：`tools/tuner/`，配套的搜索空间与算子库生成在 `tools/library/`。
- 测试用例：`tools/tuner/test/`（`python3 tools/tuner/test/test_mstuner.py`；仅 2201 纳入 `tests/run_all_test.sh`）。
- 文档：[`tools/tuner/README.md`](tools/tuner/README.md)。
- 本子项目当前为低优先级维护：非必要修改会被直接关闭，确需修改时须先参加双周 SIG 会议讨论，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。
