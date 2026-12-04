# 计划接口与执行边界

## 环境

- 使用 Python 3.10+、opencv-python、numpy、Pillow；从 PATH 或已有 imageio-ffmpeg 取得 FFmpeg。不联网下载模型，不扫描计划外的目录，不自动填写审核字段。
- 使用当前系统真实的绝对路径。示例占位路径仅说明格式，不得直接执行。Windows 使用含盘符的绝对路径。
- 输出目录必须尚不存在、父目录已存在。另存新版本；不覆盖、清理、移动或删除原片及旧成品。
- 保持原尺寸和宽高比。两类脚本均要求合集素材尺寸统一、偶数尺寸、朝向已确定；特殊旋转或非方形像素先确认无拉伸的规范化方案。
- 抱石默认30fps，允许显式指定1—120整数帧率；难度固定30fps及3倍速。原片VFR平均帧率不能作为逐帧时间证明。
- 抱石中间音轨为44.1kHz立体声PCM、输出AAC128k；难度为48kHz立体声PCM、输出AAC160k。保留声音内容，不自动增益或配乐。难度使用 atempo=1.5,atempo=2 尽量保持音高。缺音轨仅为拼接补静音并明确记录，不称恢复原声。多声道混音须先确认。

## 共用计划

先取每个指定视频最中间一帧，根据当批衣着确认本人；无本人即排除，不继续全片寻找本人。仅对通过筛选的素材检查全部独立尝试，先判实际攀爬岩点颜色，再判起点与线路布局是否相同，最后比较同线最高位置。

保存全部已审核尝试，而不是仅保存准备交付的片段。`climbing_plan.py` 只核对人工提供的数据，不能从视频自动确定身份、颜色、路线或高度。

```json
{
  "style": "bouldering",
  "input_files": ["/absolute/current/source.mp4"],
  "highest_attempts_reviewed": true,
  "selection": [{
    "file": "/absolute/current/source.mp4",
    "midpoint_reviewed": true,
    "person_present": true,
    "clothing_evidence": "仅记录当批用户告知的衣着及中间帧判断依据"
  }],
  "output_fps": 30,
  "speed": 1,
  "concatenate": true,
  "clips": [{
    "id": "route_001_attempt_01",
    "file": "/absolute/current/source.mp4",
    "start": 1.0,
    "end": 20.0,
    "attempts_reviewed": true,
    "boundaries_reviewed": true,
    "privacy_reviewed": true,
    "route_color": "蓝色",
    "route_color_verified": true,
    "route_id": "actual_route_001",
    "route_verified": true,
    "route_evidence": "实际握持岩点、真实起点、墙位和整条布局的视觉依据",
    "completion_ratio": 0.8,
    "completed": false,
    "color": "紫色",
    "color_verified": true,
    "color_evidence": "该线实际起点旁紫色贴条的证据",
    "masks": []
  }]
}
```

示例中的 true 仅说明字段类型，不表示已经审核；路径、时间及证据必须替换成当前素材的真实值。

### 字段约束

- `style`：bouldering 或 difficulty。按文件夹名称含“抱石”或“难度”分流；未知或歧义先确认。
- `input_files`：明确指定的绝对文件列表，无重复。`selection` 必须逐一覆盖，包括被排除的原片。
- `midpoint_reviewed`、`person_present`、`clothing_evidence`：中间帧审核、本人是否出现及本批衣着依据。筛本人只用中间帧；之后动作与隐私检查不是再次遍历找本人。
- `highest_attempts_reviewed`：已经检查通过筛选素材中的全部独立尝试。
- `id`：唯一安全ASCII字母、数字、下划线或连字符。允许一个文件含多个独立线路窗口；不得按文件只保留一个窗口。
- `start/end`：原片秒数，有限数字，0 <= start < end <= 片长。选同线最高一次的真实动作边界，不默认最后一次。
- `attempts_reviewed`、`boundaries_reviewed`、`privacy_reviewed`：先视觉检查再填写；不能让脚本冒充审核。
- `route_color` 与 `route_color_verified`：本人手实际抓住的岩点颜色，不是邻线、附近体积或同墙其他线，也不等于起点贴条。同一面墙不能直接合并；颜色不同必须分开，不能再按高度淘汰。
- `route_id`、`route_verified`、`route_evidence`：确认实际起点和布局后分配同线身份；确认线路前必须已确认岩点颜色。不同颜色不能共用已确认route_id；同色异线分别编号。
- 颜色或线路不确定时明确设相应 verified=false；未知线路分别保留，不强并。
- `completion_ratio`：人工估算的0—1完成比例。同线比较需用实际最高触点位置统一基准，不能直接比不同镜头像素y；比例过粗导致并列时回看真实高度，不能随意淘汰。`completed`为人工布尔值，完攀比例须为1；站地伸手不算有效爬升。
- 同线最高并列：先询问用户。得到选择后仅给被选最高尝试设 `tie_selected=true`，并填写 `tie_decision_evidence`。无证据则停止，不默认最后一次。
- 抱石 `color/color_verified` 专指实际起点贴条；紫→绿→黄→橙→红排序，同色按文件名自然数字序。任一未知、不可靠或顺序外时交付全部独立片段，不生成部分合集。
- 难度按完攀优先、完成比例降序拼接，不依赖贴条颜色。不同线路比例并列用自然文件名序保持稳定，不用于同线最高并列的取舍。

### 共用检查命令

```text
python <skill-dir>/scripts/climbing_plan.py style --folder <actual-absolute-source-folder>
python <skill-dir>/scripts/climbing_plan.py prepare --plan <actual-absolute-plan-json>
python <skill-dir>/scripts/bouldering_video.py probe --input <actual-absolute-source-video>
python <skill-dir>/scripts/bouldering_video.py sheet --input <actual-absolute-source-video> --times <confirmed-original-times> --output <new-absolute-image-path>
python <skill-dir>/scripts/bouldering_video.py check --input <actual-absolute-output-video>
```

`sheet` 可加 `--crop x1,y1,x2,y2`、`--width 270`；抱石轨迹预览可加 `--plan` 与 `--clip`。筛本人只传一个中间时刻；边界精查才传少量相邻时间。标签包含请求及实际解码时间。OpenCV读取的HLG静帧不能代替手机原片观感或成片转色验收。

## 路人脸轨迹

- 每个 masks 对象仅覆盖一名路人连续的正侧脸可见区间。转背、后脑、仅露耳及出画时拆开；本人、宣传画及画外路人不遮。
- `view`：front、side 或 front_or_side；`visual_reviewed=true`。难度另需 `face_visible_reviewed=true`。
- `start/end`：原片秒，包含在保留窗口内。`anchors` 至少两个 `[原片秒,x,y,w,h]`，原图坐标、时间严格递增、宽高为正、首尾覆盖轨迹区间。
- 抱石允许入出画的负x/y；难度当前只接收原图范围内的框，可记录实际可见面部部分。难度不接收超出原图的人物全身框，源画外手脚不可恢复。
- 难度根据最终viewport跳过画外脸。back/back_of_head轨迹被跳过；未知类别停止。抱石计划中不提交背头轨迹，验证器拒绝此类轨迹。
- 贴纸完全不透明，覆盖眼鼻嘴和侧脸轮廓。难度若贴纸余量与人物框几何相交，必须填 `visual_overlap_reviewed=true` 及 `visual_overlap_evidence`，证明最终图像没有遮本人可见肢体；框相交绝不能自动授权遮主角。
- 稀疏插值不是隐私保证。重点逐帧核对露脸入出画、快速转头、起攀全景、推近过程、中段及下降回全景。

## 抱石执行

```text
python <skill-dir>/scripts/bouldering_video.py render --plan <actual-absolute-plan-json> --output <new-absolute-version-directory>
```

输出 `clips/<id>.mp4`、`bouldering_clips.zip`、`validation.json`、`analysis/`；仅在全部贴条满足条件且 concatenate=true 时输出 `bouldering_compilation.mp4`。保留原速，从第一只手上墙起剪，同线最高尝试保留跳下与落地缓冲，不称未完攀为成功。

## 难度执行

先查看完整结构：

```text
python <skill-dir>/scripts/difficulty_video.py --schema
python <skill-dir>/scripts/difficulty_video.py --plan <actual-absolute-plan-json> --output <new-absolute-version-directory> --jobs 2
```

- 将共用计划style设为difficulty、speed=3、output_fps=30；每个保留clip增加 `top_time`、`descent_time`、`person_keys` 及 `color_conversion_reviewed=true`。
- `person_keys` 为 `[原片秒,x,y,w,h]` 的人工全身框，包含手脚并留余量，时间严格递增，覆盖start/end。
- `start <= top_time <= descent_time < end`。没有下降可见帧时脚本不支持正常回全景，不伪造下降；先说明缺录并确认另行处理方案。
- 前10个原片秒渐进推近，对应成片约3.33秒。之后身体高度至少1/4，保持宽高比、尽量保全手脚。最高点设置编码关键帧，最终下降逐步退回全景；下降阶段不强制1/4。
- 输出 `clips/<序号>_<比例>pct_<id>.mp4`、`difficulty_compilation.mp4`、`difficulty_clips.zip`、`validation.json`及`analysis/`。独立片段和合集视频流只编码一次，PCM按样本拼接再统一AAC。
- 输出时间栅格：source_time = start + output_frame / 30 * 3。末尾不足一个输出帧向上量化，偏差小于1/30成片秒；不能称时间戳完全复刻。
- 无界并发不支持，jobs仅1或2。

## 色彩门槛：不新增已验收默认方案

- 本次暂停修色，不固化Hable、去饱和参数或保留HLG/HEVC10样片为已认可默认。
- SDR采用BT.709；真实HLG不得冒充SDR或只改标签。PQ及未知制式保守停止；抱石对缺标素材可在人工确认后显式声明制式，不允许覆盖已知HDR制式。
- HDR全片渲染前先同时间、同运镜短样片，让用户在同设备对照原片确认。使用显式 `color_policy="sdr_bt709"`、用户认可的 `hlg_filter`、`hlg_filter_reviewed=true`、`hlg_filter_evidence`，每个HLG clip须 `color_conversion_reviewed=true`；未认可则停止。
- 认可的链只允许本地zscale/format/tonemap色彩滤镜，不执行shell或读取外部输入；明确输入BT.2020/HLG、实际范围、线性化和BT.709输出。难度要求真实完整元数据和与滤镜一致的输入范围，不接受source_color强行覆盖。
- 不用截图中不同裁切尺寸直接比较清晰度；保留尺寸、提高码率或输出像素不能恢复低分辨率原片已经缺失的细节。

## 回归与交付验收

```text
python <skill-dir>/scripts/example.py
python <skill-dir>/scripts/test_difficulty.py
```

设置PYTHONDONTWRITEBYTECODE=1避免缓存。测试仅用内存图像与mock，不读取私人视频、不联网，不代表整片视觉或手机HDR验收。

执行实际剪辑时分别检查：完整音画解码、时长帧数、音轨及意外静音、首尾拼接、最高关键帧、推近时间轴、下降全景、露脸区间、源SHA256及ZIP CRC。难度报告保留manual_acceptance=pending；抱石仍须手工内容验收。只有技术检查和最终画面/声音核对都完成才称正式成品；如有缺录、漏脸风险或未认可颜色，明确披露。失败时保留日志并另存新版本重试，不删除原片。
