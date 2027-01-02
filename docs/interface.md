# Finger_Input 共通インターフェース v0

## B・C の開始手順

最初に [README のマージ手順](../README.md#共通基盤を取り込む手順merge) に沿って、共通基盤を自分の担当ブランチに取り込む。

Windows、Python 3.11 以上（複数の解放失敗を ExceptionGroup で報告するため）。リポジトリ直下で実行する。仮データには pip、カメラ、MediaPipe は不要。

```powershell
python -m examples.keyboard_example
python -m examples.mouse_example
python -m unittest discover -s tests -v
```

- B は examples/keyboard_example.py を参考に左右の fingers を読み、判定結果に応じて io.key_* を呼ぶ。必要な手や指が不明なら押下継続を避け、io.release_all() で解放する。
- C は examples/mouse_example.py を参考に palm_position と movement_delta を読み、画面用の整数に変換後に io.mouse_* を呼ぶ。delta が None なら移動しない。
- 上記のサンプルのキーと移動量は API 確認用の固定値。B のカメラ入力には[片手と左手ダイヤル](keyboard-layout.md)を使う。
- 統合時は A が一つの io とフレームを管理する。毎回 io.update(frame) を一度呼び、True の場合だけ該当モードの担当処理へ渡す。消失時にも空のフレームを渡す。

### 統合版の入力経路

`python -m examples.integrated` では `examples.camera_preview` のカメラ取得・認識ループを共有し、`IntegratedInput.process` が待機中も各フレームを1回だけ `io.update` に渡す。0 は `standby`、1（左手二進数）と2（左手ダイヤル）は `combined`。右手は常にマウス用で、同一フレームに文字とクリックを確定できる。画面なしの実入力では F6・F7・F8 を使う。キーボードには座標の基準画像の縦横比（幅 / 高さ）を渡す。追尾中は元画像の比率を使う。

**統合版の入力許可**　片手の出入りでもう一方の操作が途切れるのを防ぐため、`combined` では `io.update` が左右の追跡を個別に判定する。少なくとも一方が有効なときに True を返す。左手を見失った場合や再検出直後はキーを解放してキーボード操作を拒否し、右手ならマウスボタンを解放してマウス操作を拒否する。重複・古いフレーム、切断、緊急停止では両方を停止する。単独モードの入力許可条件は変わらない。

切り替え時はカーソルのロック内で `MouseSettings.pause()` を呼び、待機モードに戻してから `KeyboardDecoder.reset()` で未確定の候補を破棄する。カメラ、HandTracker、フレーム番号、取得時刻は継続する。B・C の単独版と共通 API の呼び出し規約は維持する。

**Windows 常駐ガイド**　統合版の `--tray` は任意の表示オプション。入力先のフォーカスを保つため、カメラプレビューを閉じた状態で PySide6 のクリック透過ウィンドウを使う。`--preview` との同時指定は不可。通常起動時の依存関係と共通 API は変わらない。

カメラのワーカー上で `TraySession.process` が `IntegratedInput.process` に処理を渡す。メニューとキー編集画面を開くとマウスを解放し、未確定候補を破棄する。操作中は各フレームで `io.update` のみを呼ぶ。Qt 側は最新のガイド画像だけを受け取る。F6〜F8 はワーカーで登録・取得・解放し、登録に失敗した場合はトレイメニューで切り替える。既定は Recorder で、実入力は `--live` と開始確認が必要。

## 担当別のコード例

下の例はそれぞれ単独で実行できる。リポジトリ直下に Python ファイルとして保存して試す。どちらも PC に操作を送らない。

|変数|何が入っているか|使い方|
|---|---|---|
|`frames`|仮の認識データを順番に作るオブジェクト|ループの外で一度作る。`frames.next(...)` で次の時刻に進む|
|`frame`|1回分の認識結果。左右の手が同じ時刻に入る|`frame.left` が None なら左手は見えていない|
|`io`|現在のモードと押下中のキー・ボタンを管理するオブジェクト|`io.state.mode` で現在のモードを確認できる|
|`log`|テスト用の操作記録|`log.events` を見て意図した押下と解放が対になっているか確認する|

初検出時は `tracking_reset=True` なので、最初の `io.update(frame)` は False になる。例では2回目に進むために新しいフレームを作っている。同じフレームを再送すると重複として拒否される。

### B さん向け：左右の指を読む

以下は両手のフィールドを読む API の例。実際の `examples.keyboard_camera` は `core.keyboard.KeyboardDecoder(hands=1)` が既定。プレビューの 1 は `set_hands(1)` を呼び、2 は `set_hands("dial")` を呼ぶ。切り替え時は未確定の候補と動作履歴を消す。追跡リセット時も選択した配列を維持する。共通の操作モードは `keyboard` のまま。

画像の縦横比による判定のずれを防ぐため、カメラ側で `decoder.process(frame, io, aspect=width / height)` と指定する。引数は省略可能で既定値は 1.0。全配列で `landmarks` と該当指の `finger_angles` があれば、関節角度で不明な指を指先の伸びで補い、関節が伸びたまま掌側に倒した親指も曲げとして扱う。プレビューには判定に使った `decoder.recognized_frame` を使える。元のフレームを変更せず、共通の認識処理やマウスの判定に影響を与えない。

[左手ダイヤル](keyboard-dial.md)は左手の `landmarks[0]`、`landmarks[9]` と `fingers` を使う。`set_dial_fingers(3)` は親指と薬指を無視し、既定の `set_dial_fingers(5)` は5指を判定する。配列のキーはグループと列の文字列の組（例として `("03", "1")` は既定で a）。既存の設定ファイルに dial がなければダイヤルだけ初期値を使う。

片手は開始ポーズを省き、最初の READY フレームから文字候補を受け付ける。`arm_ms` は片手で常に0、ダイヤルの正面設定では既定90ミリ秒。ダイヤルの確定時間は `dial_hold_ms`（既定80、範囲70〜300）で指定し、`adjust_dial_hold(change_ms)` で範囲内に調整できる。調整時には未確定の候補を破棄する。片手の確定時間は引き続き `debounce_ms`（既定110）を使う。`adjust_hold(change_ms)` は片手では確定時間を80〜400ミリ秒、ダイヤルでは専用の確定時間を70〜300ミリ秒に調整する。各モードで最大100ミリ秒の一時的な指の不明を許容し、再判定を待って確定する。

起動直後の短い手形も受け付けるため、既定の正面設定時間を200から90ミリ秒、片手の確定時間を160から110ミリ秒、ダイヤルの確定時間を90から80ミリ秒に短縮した。明示指定した時間は維持する。ダイヤルの外側は01・05に固定し、角度超過で入力を停止しない。

ダイヤルは最初に左手の角度を取得した時点から、画面の真上を仮の0°としてグループを表示する。起動時に手を回すと03で止まり続ける問題を防ぐため、角度が変わっても手を開いている時間を数え直さない。`arm_ms` の間に開き始めの向きから8°を超えて動いた場合は真上を0°とし、安定していた場合は従来どおり開始時と終了時の向きの中間を0°とする。正面の設定が完了するまで入力候補は作らない。

`KeyboardDecoder.tracking_lost(now, *, left=None, aspect=1.0)` は未確定の候補を破棄し、設定済みの正面と連打防止状態を維持する。手を速く振って再検出が続くときも表示が追従するよう、左手と画像の縦横比を任意で渡せる。`left.tracking_reset` が True の場合は初検出時も角度をグループ表示に反映する。このフレームは入力確定、指を開いた判定、追跡の猶予時間の延長には使わない。時刻だけを渡す従来の呼び出しも有効。

追跡が250ミリ秒を超えて途切れると `armed` が False になり、正面を維持したまま手を開いた状態が `arm_ms` 続くと入力を再開する。曲がった指がなく、直前の確定に使った指が伸びていれば、判定対象のほかの指が1本だけ不明でも再開できる。文字の確定には引き続き対象の全指の判定が必要。モード切り替え時は `reset()` で全状態を破棄する。

`decoder.bindings(hands)` は選択した配列のコピーを返す。`decoder.set_layout(hands, keys)` でそのモードの割り当て全体を置き換える。キーは `core.keyboard.CELLS[hands]` の組、値は `ASSIGNABLE` の入力名で、省略したマスは未割り当てになる。組み込みプレビューが設定を読み込み、単独で生成したデコーダーは従来どおり初期配列を使う。変更はインスタンス内に限定し、既存のハンドラーや共通 API の呼び出し方を維持する。

片手の `binary_value(frame)` は左手の曲げた親指から順に1・2・4・8・16を足す。必要な手や指が不明なら None。手の高さは使わない。割り当ては `("binary", "00001")` から `("binary", "11101")` まで。1の初期値では c・f・j・l・q・v・x を未割り当てにし、ほかの文字の手形を維持する。開いた手（0）で同じ文字の再入力を許可し、30・31は文字にしない。

**互換性**　右手をマウス専用にするため、両手の6×6配列を廃止した。統合版の `--start 2` と両プレビューの 2 は左手ダイヤルを選ぶ。従来の `--start 3` と単独版の `--hands 2` は無効。単独版は `--dial` で起動する。`set_hands` と `set_layout` は 1 と `"dial"` のみを受け付ける。以前の設定から片手とダイヤルのカスタマイズを引き継ぎ、保存時はこの2配列だけを version 5 で書き出す。旧版は version 5 を読めない。

統合版は `KeyboardDecoder(left_only=True)` を使い、右手を含む元のフレームでマウスを処理する。単独版は既定の `left_only=False` で、ダイヤルを選んだときだけ `io.update` の前にフレームのコピーから右手を除く。グループ01〜05の中心角は順に +40°、+20°、0°、−20°、−40°。画面の右端が01で、各グループの列1も右端に置く。設定画面は上から05〜01、左から列5〜1の順に表示する。保存済みの指と文字の対応を維持するため、設定ファイルの `dial` と25マスの保存順は変わらない。

振り下ろしは統合版では左手、単独版では片手配列のときだけ右手を使い、通常のキー判定より優先する。握りと再開の両方で親指を無視する。他の4指のうち3本以上が曲がり、残りが伸びていないときに握りと判定する。操作する手の `movement_delta` と手首から中指の付け根までの長さを縦横比で補正し、握ったまま速い下降を2回以上検出してから停止した場合だけ1回送る。動作中の文字候補を破棄し、再度の振り下ろしには同じ手を開く。共通の `HandFrame` に変更はない。

`examples.keyboard_camera --live` は従来の `examples.keyboard_live` と同じ Windows 出力を使う。プレビュー自身が前面の間は送信を止めて候補を消し、ショートカットの誤作動を防ぐ。`decoder.process(frame, None, aspect=...)` なら出力せずダイヤルの正面設定と角度表示を更新できる。フォーカス変更時は `reset(keep_center=True)` で正面だけを維持する。通常起動は Recorder を使い、`--handler` と `--live` は併用できない。

`--romaji` は組み込みの `KeyboardDecoder(romaji=True)` を使う。既定は False。有効時は最初の英字の前に `io.key_tap("ime_on")` を実行し、以降は通常のキーを送る。入力先のウィンドウが変わると候補を破棄し、次の英字の前に再び IME オンを送る。変換・確定は入力先の日本語 IME に任せる。

`frame.left.fingers.index` は「この時刻の → 左手の → 指の状態のうち → 人差し指」を表す。手があるか確かめてから指を読む。

|親指|人差し指|中指|薬指|小指|
|---|---|---|---|---|
|`thumb`|`index`|`middle`|`ring`|`pinky`|

```python
from core.hand_state import FingerState, HandState
from core.input_controller import InputController, Recorder
from core.mock_data import MockFrames

def read_fingers(frame, io):
    if frame.left is None or frame.right is None:
        io.release_all()
        return
    index = frame.left.fingers.index
    thumb = frame.right.fingers.thumb
    if index is None or thumb is None:
        io.release_all()
        return
    print(index, thumb)  # True False
    # ここで B が文字を決める。確定した瞬間だけ io.key_tap(key) を呼ぶ。

frames = MockFrames()
log = Recorder()
with InputController(log) as io:
    io.set_mode("keyboard")
    for _ in range(2):
        frame = frames.next(
            left=HandState("left", FingerState(index=True)),
            right=HandState("right", FingerState(thumb=False)),
        )
        if io.update(frame):
            read_fingers(frame, io)
```

`thumb=False` は「曲げている」。`thumb=None` に変えると判定を保留し、何も表示しない。`if not thumb` は両方に当てはまるため、曲げだけを調べるときは `thumb is False` を使う。長押しには `key_press` と `key_release` を使う。

### C さん向け：位置と移動量を読む

例では右手を使う。左手を使う場合は仮データの `right=`、`"right"`、読み取り側の `frame.right` をすべて左手に揃える。

```python
from core.hand_state import HandState
from core.input_controller import InputController, Recorder
from core.mock_data import MockFrames

def read_motion(frame, io):
    hand = frame.right
    if hand is None or hand.movement_delta is None:
        io.release_all()
        return
    dx, dy = hand.movement_delta
    print(hand.palm_position, dx, dy)  # (0.75, 0.25) 0.25 -0.25
    # ここで C が移動量を整数の画面 px に変換し、io.mouse_move(px, py) を呼ぶ。

frames = MockFrames()
log = Recorder()
with InputController(log) as io:
    io.set_mode("mouse")
    for point in [(0.5, 0.5), (0.75, 0.25)]:
        frame = frames.next(right=HandState("right", palm_position=point))
        if io.update(frame):
            read_motion(frame, io)
```

この例では画像幅の 25% だけ右へ、高さの 25% だけ上へ動く。2点目も `(0.5, 0.5)` にすると移動量は `(0.0, 0.0)`（静止）になる。移動量が `None` なら比較できない。絶対位置を画面座標に変換して指定するときは `mouse_move_to(x, y)` を使う。

**統合時**は A が `frames.next(...)` に相当する処理と `io.update(frame)` を担当する。B・C は上の `read_fingers` や `read_motion` に相当する関数で、渡された `frame` と `io` をそのまま使う。関数名は例であり、担当側で再度 `update` しない。

### 担当関数の指定方法

[チーム共通のセットアップ](../README.md#チーム共通のセットアップ) 後、上の例から関数部分だけを取り出して試せる。例としてリポジトリ直下の `my_trial.py` に `read_fingers` または `read_motion` の関数定義を保存し、次のうち該当するコマンドを実行する。ファイル名と関数名は任意。

```powershell
.\.venv\Scripts\python.exe -m examples.keyboard_camera --handler my_trial:read_fingers
.\.venv\Scripts\python.exe -m examples.mouse_camera --handler my_trial:read_motion
```

- `--handler モジュール名:関数名` は Python の import を行う。自分で確認したローカルコードだけを指定し、モジュール直下で実機入力や別のループを開始しない。
- テスト側がモードを設定して毎回 `io.update(frame, camera_connected=True)` を呼ぶ。READY のフレームだけが担当関数に届く。片手だけでも READY になるため、必要な手や指は関数内で確認する。関数内では渡された `io` のみを使う。
- 操作の履歴はメモリ上に直近20件を保持する。記録テストは標準でプレビューを表示する。描画を省くには `--no-preview` を付ける。表示時は画面下部に最後の操作が残るので、現在の押下状態とは区別する。手が消失したときや終了時には保持していた入力を解放する。録画、実入力、ジェスチャーによるモード切り替えは行わない。

## 確定する受け渡し規約

core.hand_state のデータ型と以下の公開名を認識エンジン差し替え後も原則維持する。入力側は読み取り専用として扱う。型の ? は None も許すことを示す。判定不能と False、移動不明と静止 (0, 0) を区別する。

|型|フィールド|Python 型|意味|
|---|---|---|---|
|HandFrame|frame_id|int|系列内で増加するフレーム番号|
||timestamp_ms|int|単調時計に基づく取得時刻 ms。系列内で増加、日時ではない|
||left, right|HandState?|本人の左手・右手。未検出ならそれぞれ None|
||audio|AudioLevel?|任意の音量情報。既存の位置引数を維持するため末尾に追加し、既定は None|
|AudioLevel|timestamp_ms|int|マイクのコールバック処理時刻（単調時計のミリ秒）。画像の取得時刻とは独立|
||rms|float|直近約50msのモノラル音量の二乗平均平方根。無音は0、振幅の基準は1。デシベル値ではない|
|HandState|handedness|Literal["left", "right"]|本人の左右。格納先と一致させる|
||fingers|FingerState|未判定時は全指 None のオブジェクト|
||landmarks|tuple[tuple[float, float, float], ...]?|骨格21点の (x,y,z)。点数不足なら全体を None|
||finger_angles|dict[str, tuple[float, ...]]?|指名ごとの関節角度列、度。取得不能な指は省略|
||finger_contacts|FingerContacts|親指の先と他の4指の先の接触推定。既存の位置引数を維持するため末尾に追加。省略時は全組が None|
||contact_distances|dict[str, float]?|接触判定の調整用に末尾へ追加。キーは FingerContacts の各フィールド名。計算できない組は省略、全組不明なら None|
|FingerContacts|thumb_index, thumb_middle, thumb_ring, thumb_pinky|bool?|順に人差し指、中指、薬指、小指。True は接触推定、False は離れ、None は不明|
||palm_position|tuple[float, float]?|フレーム内の掌中心の絶対位置 (x,y)。カメラ認識時は平滑化済み|
||movement_delta|tuple[float, float]?|同じ手の前フレームからの変位 (dx,dy)|
||is_stable|bool?|指の形が安定したか|
||stable_duration_ms|int?|同じ形の継続時間 ms|
||tracking_reset|bool?|初検出・再検出・追跡切断時は True、継続時は False|
|FingerState|thumb, index, middle, ring, pinky|bool?|親指から小指の順。True は伸び、False は曲げ、None は不明。is True / is False で判定|
|SystemState|mode|Literal["standby", "keyboard", "mouse", "combined"]|現在の操作モード。初期値 standby|
||running|bool|セッション稼働中。初期値 True、終了・緊急停止で False|
||emergency_stopped|bool|緊急停止済み。初期値 False|
||camera_connected|bool?|接続 True、切断 False、仮データ・不明 None|

### 親指の曲げ判定

親指を掌に折り込んでも関節が伸びている場合があるため、親指だけは角度判定に位置補正を加える。両関節の角度が取得でき、人差し指の付け根（5）から小指の付け根（17）への軸上で、親指先（4）が掌幅の15〜115%の位置にあり、親指の第2点（ランドマーク2）から小指側へ掌幅の30%以上進み、軸との3次元距離が掌幅の55%以内なら、fingers.thumb を False とする。これらは暫定値。従来の True / None が False になる場合がある。finger_angles の値と接触判定は変わらない。

グーでは、親指以外の4本がすべて曲げと確定し、親指先が人差し指か中指の第2関節から指先までのいずれかの点（6〜8、10〜12）に親指長の40%以内まで近づいた場合も、親指を曲げとする。親指長は点1〜4の3区間の長さの合計。親指長が手首から中指の付け根までの距離の90%未満なら、この補正では確定済みの伸びを維持する。親指を立てた手の誤判定を抑えるための暫定条件で、接触判定やクリック条件は変更しない。

## ピース時の小指の判定

中指が伸び、薬指が曲がり、小指の両関節角度が取得できたときは、小指の先が付け根より手首に近ければ、付け根から折れているとみなす。関節が伸びていても小指の判定が True から False に変わることがある。小指が判定保留で両関節とも145度未満なら、付け根から指先の直線距離が点17〜20の3区間の合計の85%以下の場合も曲げとする。

## 親指との接触を読む

`frame.right` があるとき、`frame.right.finger_contacts.thumb_index is True` なら右手の親指と人差し指の先が近い。左右とも各組を毎フレーム独立に判定し、同時接触も許す。接触中は True が続く。クリックへの変換、長押し時間や感度は C が決める。手の消失や判定不明を指を離した操作として扱わない。

仮データで試す例

```python
from core.hand_state import FingerContacts, HandState
from core.mock_data import MockFrames

contacts = FingerContacts(thumb_index=True, thumb_middle=False)
frame = MockFrames().next(right=HandState("right", finger_contacts=contacts))
print(frame.right.finger_contacts.thumb_index)  # True
```

接触の見逃しを減らすため、MediaPipe のワールド座標で親指先（4）と各指先（8, 12, 16, 20）に加え、指先から隣の関節へ30%戻った点（掌幅の6%まで）も指の腹の近似として使う。奥行き差を通常は0.65倍し、各組の最短距離を掌幅（5と17の距離）で割った値が画面の Dist。小さいほど近く、実寸ではない。

親指と人差し指・中指の各組では、つまむ姿勢で奥行きの推定誤差による見逃しを減らすため、次の条件をすべて満たすときだけ奥行き差を0.28倍する。APIの型とOn/Offの閾値は変わらないが、この姿勢では Dist が小さくなり接触に変わる場合がある。

- ワールド座標のXY平面で指先間が掌幅の22%以内、奥行き差が掌幅以内。
- XY平面で両指の末節が逆向きに近く（方向のコサインが−0.2未満）、指先間が隣の関節同士より掌幅の12%以上近い。
- 握った手を除くため、対象の2本以外に、手首から指先までの距離が手首からその指の付け根までの1.3倍を超える指がある。

カメラプレビューは `HandTracker.convert(..., image_size=(幅, 高さ))` に座標の基準画像のサイズを渡す。追尾時は座標を戻した後の全体画像を使う。省略時と `finger_contacts(world)` は従来の3D判定を維持する。

画像サイズがある場合、親指と人差し指・中指の一方の Dist が0.35超〜0.85以下で、もう一方が0.44以上のときだけ、同じフレームの画像座標で再確認する。手首から中指の付け根までの画像上の長さを L（40ピクセル以上）とし、指先間が0.22 L以内、隣の関節間が指先間より0.18 L以上広く、もう一方の指先が親指先から0.8 L以上離れていれば、Dist と「0.35 × 指先間距離 / (0.20 L)」の小さい方を使う。この場合の Dist は画像上の近さも反映する。追加推論やフレーム待ちは行わない。

On/Off は暫定で 0.35 以下を接触、0.44 以上を離れ、その間は直前の判定を維持する。組ごとの設定は core/recognition.py の CONTACT_LIMITS。履歴がない中間域や計測できない場合は None。手の消失や500 msを超える追跡の中断で履歴をリセットする。皮膚の接触を直接測るものではなく、指の重なりで誤判定する場合がある。

画像サイズを指定した場合、親指と人差し指・中指のどちらか一方だけが新たに接触したときは、握り込みや座標の食い違いによる誤操作を抑えるため、次のいずれかなら該当する接触を `None`（判定保留）にする。Dist はそのまま残るので、操作には `finger_contacts` を使う。

- 親指以外の4本中3本以上が曲がり、伸びていると判定した指がない。
- L が40ピクセル以上で、画像上の指先間距離が0.45 Lを超える。
- L が40ピクセル以上で、もう一方の Dist が0.60以下の場合、親指先から候補までの画像上の距離を d、もう一方までを e とする。e が d − 0.08 L 未満なら保留する。e が0.30 L以下で、かつ「e が d + 0.06 L以下」「人差し指・中指のいずれも伸びと確認できない」のどちらかを満たす場合も保留する。反対側の接触には振り替えない。
- 接触候補のどちらかの指で、ワールド座標上の末節の長さが、それより手首側の2区間の合計と、手首から中指の付け根までの距離の60%を両方とも超える。指先の座標だけが大きくずれた場合の誤接触を抑えるための条件で、長さが取れないときは適用しない。

保留条件が消えればそのフレームで再判定する。継続中の接触、離れ、同時接触、掌の移動にはこの補正を適用しない。

画像サイズを指定した場合、親指と人差し指・中指の片方だけが接触中に、小さく開いても接触が残るのを防ぐため、上記の中間域でも解除する場合がある。75 ms以内の連続2フレームで、Dist が0.365以上かつ画像上の指先間距離が0.23 L以上（L は40ピクセル以上）で、もう一方は前回非接触、今回の Dist が0.44以上なら解除する。

ドラッグ中の一時的な途切れを抑えるため、画像サイズを指定した場合は、次の条件をすべて満たすときだけ `thumb_index` の解除を1フレーム保留する。

- フレーム間隔は50 ms以内で、前回まで100 ms以上、親指と人差し指が接触し、親指と中指は非接触。
- 人差し指の Dist が前回0.35以下から今回0.44〜0.60に変化し、中指の Dist は今回0.44以上。
- L が40ピクセル以上で、画像上の親指先と人差し指先の距離が0.23 L未満。

Dist は実測値を残す。次のフレームでは保留した接触を引き継がず、0.35以下に戻らなければ非接触とする（計測不能なら `None`）。明確に離れたときは即時解除する。追加の推論や掌の移動の待機はなく、APIの型は変わらない。

## 暫定の座標・認識仕様

利用者から見た鏡像を基準とする。左上 (0,0)、右下 (1,1)、右と下が正。x は画像幅、y は高さで正規化する。未反転画像は A が x を 1-x に一度だけ変換し、左右ラベルを本人基準に揃える。B・C は再反転しない。掌の変位は今回の位置から前回の位置を引いた値で、速度でも画面ピクセルでもない。初回・再検出時や比較不能時は None。

### カメラからの受け渡し

[起動方法](../README.md#カメラで手を確認する)。`examples/camera_preview.py` が鏡像にしてから MediaPipe に渡す。鏡像ではモデルの左右分類が逆になるため、`HandTracker.convert(result, timestamp_ms, mirrored=True)` が左右ラベルだけを補正する。座標・変位は再反転しない。既に本人基準のラベルを渡す場合は従来どおり引数を省略する。左右は画面上の位置で決めない。

- 骨格は手首（0）、親指から小指の順に各4点（1～20）。z は手首基準で手前が負、画像幅相当の相対単位。掌中心の測定値は手首と親指以外の付け根（0, 5, 9, 13, 17）の x, y の平均。
- カメラの微小な揺れを抑えるため、左右の掌を別々に、経過時間に応じて指数平滑化する。前回の出力と測定値との距離が大きいほど新しい値を優先し、正規化座標で距離 0.02 以上なら測定値をそのまま使う。小さな動きには追従の遅れが生じる。初回と追跡リセット時は履歴を使わない。
- 100ms以内の連続フレームで掌が同じ方向に進むときは、前回の変位と今回の測定値の方向を使って平滑化を弱める。停止・反転時に前方へ予測移動は加えない。マウス側の補間や感度設定は独立して適用する。
- movement_delta は平滑化後の palm_position 同士の差。指の骨格・角度・接触判定や MockFrames は補正対象外。マウス感度と操作の判定は引き続き C が調整する。
- 左右の分類スコアが 0.6 未満なら採用しない。同じ側に複数の候補があれば最高スコアを採用。初回、消失後、前回から 500 ms 超のときは tracking_reset=True、movement_delta=None。
- finger_angles は各指4点のうち中央2関節の内角を付け根側から順に格納する。MediaPipe の3次元ワールド座標から計算し、小さい方が145度以上なら伸び、130度以下なら曲げ。親指には上記の位置補正も適用する。ワールド座標がなければ角度も指の状態も不明。
- 人差し指と中指が伸び、薬指と小指が曲がったときは、親指で折った指を押さえる姿勢も判定する。親指先が人差し指の付け根から小指の付け根方向に掌幅の8%以上入り、点14〜16または18〜20のいずれかまでの3次元距離が掌幅の45%以内なら、親指の関節が直線的でも `fingers.thumb` を False とする。角度の実測値や接触判定、APIの型は変えない。
- 130度超145度未満では、斜めから見たときの判定保留を減らすため、親指以外は手首から付け根へのベクトルと付け根から指先へのベクトルのコサインを使う。0.55以上なら伸び、−0.20以下なら曲げ。ここで未確定の薬指・小指は、手首から指先までの距離が手首から付け根までの有効な距離の1.2倍以内なら曲げとする。
- 同じ中間域の親指は、点1〜4の直線距離を3区間の長さの合計で割った比率と、親指先から人差し指・中指の付け根までの距離（掌幅単位）を使う。比率が0.90以下で人差し指まで0.65以内、または比率が0.94以下で人差し指まで1.0以内かつ中指まで0.85以内なら曲げ。比率が0.95以上で人差し指まで1.1以上かつ中指まで1.2以上なら伸び。掌への折り込み判定は優先する。
- 横向きのパーで奥行きの推定誤差による誤入力を減らすため、`HandTracker.convert` に画像サイズがあり、全指の角度が取れた場合は画像上の伸びも確認する。薬指と小指がともに曲げなら適用しない。手首から中指の付け根までが40px以上、掌幅がその0.5〜1.3倍で、次の条件をすべて満たすときだけ5本を伸びとする。角度の実測値、APIの型、入力の確定時間は変えない。
  - 親指以外の各指で、手首から指先が手首から付け根の1.6倍以上。付け根から指先の直線距離が各区間の合計の97%以上。
  - 手首から親指先が手首から人差し指の付け根の1.1倍以上。親指先から小指の付け根までが掌幅以上で、点2〜4の直線距離が2区間の合計の97%以上。
- 親指だけを折った4本指とパーを区別するため、同じ画像座標で親指先と小指の付け根の位置関係も確認する。全指の角度があり、掌幅が手首から中指の付け根までの長さ L の0.5〜1.3倍のときに適用する。ただし薬指と小指が両方とも曲げのときは除く。手首から親指先までが手首から人差し指の付け根までの1.05倍以内、かつ親指先が小指の付け根から掌幅の80%以内なら、次のどちらかを満たす場合に親指のみ曲げとする。
  - L が20px以上で、3Dの判定で親指以外の4本がすべて伸びている。
  - L が40px以上で、親指以外の4本がすべて上記の画像上の伸びの条件（1.6倍以上かつ97%以上）を満たす。
- 4本指とパーの補正に先立ち、親指で薬指か小指の一方を押さえているか確認する。全指の角度があり、人差し指と中指が伸び、L が20px以上、掌幅が0.5〜1.3 Lの場合に、以下をすべて満たすと親指と押さえた指を曲げとする。接触判定やキー配置は変更しない。
  - 親指先と押さえた指先の間隔が画像上で0.28 L以内、かつ3Dでも手首から中指の付け根までの距離の半分以内。
  - もう一方の指は3Dで伸び判定で、親指先から画像上で0.6 L以上離れている。
  - 画像上で手首から指先までの距離が、手首から各指の付け根までの距離に対し、押さえた指は1.4倍以内、もう一方は1.5倍以上。
- ピースとパーの境界で判定が揺れるのを抑えるため、直前のフレームに同じ側の手があり、時間差が75ms以内なら、直前の姿勢に応じて親指の判定にヒステリシスを適用する。追加のフレームは待たない。ほかの条件は現在のフレームで再確認する。
  - ピースを維持するときは親指先の入り込みを掌幅の2%以上、折った指までの距離を52%以内とする。`finger_shape(world, previous=...)` の任意引数には直前の `FingerState` を渡せる。省略時は従来どおり単独フレームで判定する。
  - パーを維持するときは、画像上の手首から親指先までの距離を、手首から人差し指の付け根までの1.05倍以上とする。
- 補正により従来の None が True / False に変わることがある。条件を満たさない中間域は不明のまま。指の重なりで骨格推定が崩れた場合は誤判定し得る。
- is_stable と stable_duration_ms は未実装のため None。実際の操作に使う前に左右判定や安定性の確認が必要。

## 仮データ

core.mock_data.MockFrames() は系列ごとに一度生成する。next(*, left: HandState? = None, right: HandState? = None, step_ms: int = 33) -> HandFrame は番号 0 から始まり、仮時刻を正の step_ms ずつ進める。毎回両手の入力を指定し、省略した手は消失扱い。位置が揃えば差を自動計算し、継続中は明示した movement_delta が優先。初回・再検出・明示的な tracking_reset=True では変位を破棄する。前回の出力をそのまま渡すとリセット指定も引き継ぐため、入力用の HandState を使う。

```python
from core.hand_state import FingerState, HandState
from core.mock_data import MockFrames

frames = MockFrames()
left = HandState("left", FingerState(thumb=False, index=True, ring=None))
right = HandState("right", palm_position=(0.4, 0.5))
first = frames.next(left=left, right=right)
moving = frames.next(left=left, right=HandState("right", movement_delta=(0.1, 0.0)))
lost = frames.next(left=left)
again = frames.next(left=left, right=right)
```

## 遠距離モードの座標

`--far` 指定時だけ、元画像の短辺を倍率で割った正方形が認識画像になる。パラメーター `--center X Y` は元画像の鏡像を基準とする。出力の landmarks、palm_position、movement_delta は切り出した画像を基準に正規化し、通常と同じ向きで渡す。切り出し位置は起動中固定。範囲外への移動は通常の手の消失として扱う。既定の画角とデータ型は変わらない。

`--far` と `--follow` を併用すると、右手優先で前回検出した手の外接矩形の中心に認識範囲が追従する。枠が動いた分をカーソル移動に含めないため、この場合は平滑化の前に座標を元の鏡像全体の基準に戻す。ワールド座標は変更しない。消失時に約400ms保持するのは枠の位置のみで、手の状態や入力許可は保持しない。画面全体の探索は行わない。

## マイク（任意）

カメラ起動時に `--mic` がある場合だけ既定の入力機器を開く。認識後、ハンドラーへ渡す時点の最新値を `frame.audio` に付与する。同じ値が複数フレームに渡るため、新しい音量かどうかは `frame.audio.timestamp_ms` で確認する。無効時、初回受信前、受信エラー、250ms超の古い値は None。音量だけで発話の有無は確定できない。手の検出や入力許可の条件は変わらない。

## 入力と安全管理

core.input_controller の Recorder() を作り、with InputController(log) as io で使う（log は Recorder インスタンス）。省略時も記録のみ。log.events は (操作名, 引数...) のリストで、単発・同時押しも押下と解放に展開する。モードと押下履歴の食い違いを避けるため、別の mode_manager は設けず io が一括管理する。io.state は SystemState。

|呼び出し|戻り値・動作|
|---|---|
|set_mode(mode: Mode)|bool。変更時に全解放。停止済みなら False。不正なモードは ValueError|
|update(frame: HandFrame, *, camera_connected: bool? = None)|bool。入力可能なら True。手なし・切断時は全解放。消失・追跡リセットは combined のときのみ該当側を停止し、単独版では全解放|
|key_press(key: str), key_release(key: str)|bool。押下を維持、指定キーを解放|
|key_tap(key: str), key_combo(keys: list[str])|bool。単発、または順に押し逆順に解放。既に保持中のキーを維持|
|mouse_move(dx: int, dy: int), mouse_move_to(x: int, y: int)|bool。相対移動、絶対移動。Windows 画面座標 px、右・下が正|
|mouse_press(button: str), mouse_release(button: str), mouse_click(button: str)|bool。長押し、解放、単発|
|mouse_scroll(dx: int, dy: int)|bool。横・縦のスクロール段数。右・上が正、実際の量は OS 設定依存|
|release_all()|None。管理中の押下を逆順に解放。失敗時も残りを試し、停止して ExceptionGroup を送出。失敗した項目は再試行可能|
|emergency_stop()|None。停止を固定し、待機・全解放。解除 API は設けず明示的な新規起動が必要|

キーは半角小文字 a～z、数字、ctrl / shift / alt / enter / space / backspace / tab / esc / left / right / up / down / delete / ime_on。日本語入力開始時に有効な IME をオフにしないため、Windows の [VK_IME_ON](https://learn.microsoft.com/en-us/windows/win32/inputdev/virtual-key-codes)（0x16）に対応する ime_on を追加した。既存キーと呼び出し方法は変わらない。ボタンは left / middle / right。F12 は停止専用。操作の True は受付を示し、重複押下・未保持の解放は何もしない。待機中、別モード、停止中、有効フレームなしでは False。OS への到達保証はない。送信例外は停止・解放して伝播する。

### フレームの順序と再接続

- 同じ io では frame_id と timestamp_ms をともに非負で厳密に増加させる。片方でも前回以下なら全解放し、次の有効な update まで操作を拒否する。待機・消失・追跡リセット・切断中も順序を記録し、モード変更では履歴を消さない。再接続時も A が番号と時計を継続する。
- カメラ使用時は最初から camera_connected=True を渡す。切断通知 False は重複フレームでも有効。None は前回の接続状態を維持し、切断後は新しいフレームと明示的な True が揃うまで再開しない。切断中に渡したフレームへの True の付け直しも不可。追跡リセットした手はその回の入力に使わない。
- Windows 実入力のカメラ使用時は取得時点の time.monotonic_ns() // 1_000_000 を timestamp_ms に使う。番号が新しくても切断通知以前の取得、未来時刻、取得から500 ms超のフレームを拒否する。500 ms は処理遅延の実測前の暫定上限。記録用でも InputController(log, clock_ms=ミリ秒を返す関数) で同じ検証ができる。仮データは従来どおり接続引数を省略し、仮時刻の順序のみを検証する。

取得自体が止まる場合は呼び出し元が例外処理で with を抜けるか emergency_stop() を呼ぶ。時刻判定は update 時のみ行う。通常終了・例外終了では with を抜ける際に解放する。プロセス強制終了、フリーズ、OS が入力を拒否した場合は解放を保証できない。

## Windows 専用の手動確認（未実施）

実入力は `core.windows.windows_input()` の with 内だけで使用する。F12 監視を `core.windows.watch_f12(controller)` に分離し、実入力と常駐版の表示確認の両方で使用する。実入力の呼び出し方法は変わらない。表示確認では Recorder を維持し、Windows への出力デバイスを作らない。監視は各セッション内だけで、キー内容は記録しない。F12 自体は他アプリにも届き得る。

常駐版は起動した端末の Ctrl+C（SIGINT）も受け付ける。Qt のタイマーで停止要求を確認し、入力を停止してからカメラ処理の終了を待つ。終了時に元のシグナルハンドラーを復元する。ほかのアプリでの Ctrl+C は対象外。

1. 作業を保存し、他アプリを閉じて通常権限の空の端末にフォーカスする。次のコマンドを順に実行する。
2. SEND を入力して Enter を押すと x を1回送り、ポインターを右に10 px 移動する。端末からフォーカスを移さない。
3. 10秒以内に物理 F12 を押し、停止後のモード変更結果が False であることを確認する。入力欄の x を消し Enter で終了する。タイムアウトは成功扱いにしない。
4. 長押し中の解放、同時押し、ドラッグ、スクロール、DPI・複数画面の挙動はこの確認の対象外。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.manual_windows
```

## Windows 検証記録

Windows 10.0.26300、Python 3.13.14。-S で外部パッケージを読み込まずに確認した。

|実行コマンド|結果|
|---|---|
|python -S -m unittest discover -s tests -v|既存9件とフレーム順序・切断・取得時刻の回帰5件。F12 と Windows デバイスは代替オブジェクトで検証|
|python -S -m examples.keyboard_example|両手の状態と押下・解放4件を記録|
|python -S -m examples.mouse_example|変位と移動・押下・解放3件を記録|
|.\.venv\Scripts\python.exe -m pip check|依存関係の不整合なし|

仮想環境で pynput 1.8.2 の import、両 Controller の生成、F12 と対応キー名を確認。実機送信、実際のフック動作は未検証。

カメラ追加後は `python -S -m unittest discover -s tests` で既存14件と認識変換4件が成功。内蔵カメラで `--frames 300` を実行し、手あり8フレーム、両手0フレーム。手を映していた時間は不明で、検出精度の測定値ではない。左右の同時検出はテスト画像で確認した。
