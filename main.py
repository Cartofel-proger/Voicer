import atexit
from datetime import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from faster_whisper import WhisperModel
import numpy as np
import sounddevice as sd
from ddgs import DDGS
from openai import OpenAI
from vosk import Model, KaldiRecognizer

# === НАСТРОЙКИ ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model")
PIPER_MODEL = os.path.join(BASE_DIR, "ru_RU-dmitri-medium.onnx")
SAMPLE_RATE = 16000
WAKE_WORD = "джарвис"


# Настройки записи команды для Whisper
SILENCE_THRESHOLD = 1500  # Поднято под шум кулеров
SILENCE_DURATION = 1.0
MAX_RECORD_SECONDS = 10

# === НАСТРОЙКИ ИИ (Локальная Ollama) ===
OLLAMA_CLIENT = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1",
)
MODELS = {
    "7b": "qwen2.5:7b",
    "14b": "qwen2.5:14b",
}
OLLAMA_MODEL = MODELS["7b"]  # По умолчанию запускаемся на быстрой

# === СЛОВАРЬ ПРИЛОЖЕНИЙ ===
APPS = {
    "браузер": ["firefox"],
    "интернет": ["firefox"],
    "стим": ["steam"],
    "steam": ["steam"],
    "игры": ["steam"],
    "ресурсы": ["resources"],
    "диспетчер": ["resources"],
}

# === СОСТОЯНИЯ ===
q = queue.Queue()
is_sleeping = False
voice_input_enabled = True   # Слушает ли микрофон
voice_output_enabled = True  # Озвучивает ли ответы (Piper)
is_busy = False              # True, пока думает/ищет/говорит (блокирует микрофон)
response_mode = "fast"       # "fast" или "deep"

whisper_model = None
chat_history = []  # Хранит историю диалога
ollama_process = None
# Для безопасного подтверждения команд терминала
pending_command = None
confirm_event = threading.Event()
confirm_approved = False

# Описание инструмента для Ollama (qwen2.5)
TERMINAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_terminal_command",
            "description": (
                "Выполняет bash-команду в терминале Linux (CachyOS). "
                "Используй ТОЛЬКО когда пользователь явно просит проверить систему, файлы, "
                "диски, процессы, конфиги или выполнить действие на ПК."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Точная bash-команда для выполнения в терминале"
                    }
                },
                "required": ["command"]
            }
        }
    }
]


def log(message):
    now = datetime.now().strftime("%H:%M:%S")
    print(f"\r[{now}] {message}")


def start_ollama():
    global ollama_process
    if ollama_process is None:
        log("Запуск локального сервера Ollama...")
        ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        atexit.register(stop_ollama)


def stop_ollama():
    global ollama_process
    if ollama_process is not None:
        log("Остановка Ollama...")
        ollama_process.terminate()
        try:
            ollama_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            ollama_process.kill()
        ollama_process = None


def flush_audio_queue():
    while not q.empty():
        try:
            q.get_nowait()
        except queue.Empty:
            break


def callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    # Не пишем звук в очередь, если микрофон выключен или Джарвис занят
    if voice_input_enabled and not is_busy:
        q.put(bytes(indata))


def notify(message, timeout=2.5):
    log(f"[Джарвис] {message}")

    def _send_and_close():
        try:
            out = subprocess.check_output([
                "notify-send", "-p",
                "-h", "string:x-canonical-private-synchronous:jarvis",
                "-h", "boolean:transient:true",
                "Джарвис",
                message[:200]  # Чтобы длинные Deep-ответы не ломали уведомление
            ], text=True).strip()

            if out.isdigit():
                threading.Timer(timeout, lambda: subprocess.Popen([
                    "gdbus", "call", "--session",
                    "--dest", "org.freedesktop.Notifications",
                    "--object-path", "/org/freedesktop/Notifications",
                    "--method", "org.freedesktop.Notifications.CloseNotification",
                    out
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)).start()
        except Exception:
            pass

    threading.Thread(target=_send_and_close, daemon=True).start()


def speak(text):
    """Быстрая локальная озвучка через Piper TTS (без интернета)."""
    if not voice_output_enabled:
        return
    if not os.path.exists(PIPER_MODEL) or not shutil.which("piper-tts"):
        return

    wav_file = os.path.join(BASE_DIR, "reply.wav")
    try:
        subprocess.run(
            ["piper-tts", "--model", PIPER_MODEL, "--output_file", wav_file],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )
        subprocess.run(
            [
                "mpv", "--no-video",
                "--af=lavfi=[highpass=f=450,lowpass=f=2800,aphaser=in_gain=0.6:out_gain=0.8:delay=3.0:decay=0.5:speed=1.5,acrusher=bits=7:mode=log:aa=1]",
                wav_file
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception as e:
        log(f"[Ошибка озвучки Piper] {e}")


def search_web(query):
    for backend in ("yandex", "bing", "duckduckgo", "google"):
        try:
            results = DDGS(timeout=10).text(
                query,
                region="ru-ru",
                max_results=3,
                backend=backend
            )
            if results:
                log(f"[Поиск сработал через {backend}]")
                return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
        except Exception:
            continue
    return ""



def compact_history():
    global is_busy, chat_history
    if len(chat_history) < 2:
        notify("История и так пустая, сжимать нечего.")
        return

    is_busy = True
    old_count = len(chat_history)
    notify(f"Сжимаю контекст ({old_count} сообщ.)...", timeout=3)

    def _run():
        global is_busy, chat_history
        try:
            dialogue_text = "\n".join(
                f"{'Пользователь' if m['role'] == 'user' else 'Джарвис'}: {m['content']}"
                for m in chat_history
            )
            response = OLLAMA_CLIENT.chat.completions.create(
                model=OLLAMA_MODEL,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Ты модуль сжатия памяти ИИ. Сделай максимально краткую выжимку диалога "
                            "СТРОГО на русском языке (3-5 предложений). Сохрани все важные факты, "
                            "имена, технические детали и текущую тему, убери приветствия и воду."
                        )
                    },
                    {"role": "user", "content": dialogue_text}
                ]
            )
            summary = response.choices[0].message.content.strip()

            # Заменяем всю длинную историю на одну компактную пару
            chat_history = [
                {"role": "user", "content": f"Краткое содержание нашего прошлого разговора:\n{summary}"},
                {"role": "assistant", "content": "Принял, буду учитывать этот контекст дальше."}
            ]
            print(f"\n--- [Контекст сжат: {old_count} -> 2] ---\n{summary}\n----------------------------------\n")
            notify("Контекст успешно сжат", timeout=3)
        except Exception as e:
            notify(f"Ошибка сжатия: {e}", timeout=4)
        finally:
            time.sleep(0.3)
            flush_audio_queue()
            is_busy = False

    threading.Thread(target=_run, daemon=True).start()

def run_terminal_with_confirm(command):
    """Запрашивает подтверждение в чате и выполняет команду только после 'y'."""
    global pending_command, confirm_approved

    confirm_event.clear()
    confirm_approved = False
    pending_command = command

    print(
        f"\n========================================\n"
        f"⚠️  ЗАПРОС НА КОМАНДУ В ТЕРМИНАЛЕ:\n"
        f"    {command}\n"
        f"Разрешить выполнение? (y/N): ",
        end="",
        flush=True
    )
    notify("Требуется подтверждение команды в терминале", timeout=5)

    # Ждём ответа пользователя из chat_input_loop
    confirm_event.wait()
    pending_command = None

    if not confirm_approved:
        log("Команда отклонена пользователем.")
        return "Пользователь ОТКЛОНИЛ выполнение этой команды."

    log(f"Выполняю команду: {command}")
    try:
        res = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        output = (res.stdout or "") + (res.stderr or "")
        output = output.strip() or "(команда выполнена успешно, вывод пуст)"
        # Обрезаем слишком длинный вывод, чтобы не забить память модели
        return output[:2000]
    except subprocess.TimeoutExpired:
        return "Ошибка: команда выполнялась слишком долго (>30с) и была прервана."
    except Exception as e:
        return f"Ошибка выполнения: {e}"
def ask_ai(question, from_chat=False):
    global is_busy
    is_busy = True

    mode = response_mode
    if mode == "deep" and not from_chat:
        mode = "fast"

    notify(f"Думаю ({mode.upper()})...", timeout=2)

    def _request():
        global is_busy
        try:
            search_triggers = ("погугли", "найди", "погода", "курс", "новости", "сегодня", "сейчас", "счет", "вышла", "вышел")
            context = ""
            if any(word in question.lower() for word in search_triggers):
                notify("Ищу в интернете...", timeout=2)
                web_data = search_web(question)
                if web_data:
                    context = f"\n\nВот свежие данные из поиска, обязательно используй их для ответа:\n{web_data}"
                else:
                    notify("Не удалось получить данные из интернета", timeout=4)
                    return

            if mode == "deep":
                sys_prompt = (
                    "Ты интеллектуальный помощник Джарвис в режиме глубокого анализа (Deep). "
                    "Отвечай СТРОГО на русском языке (никаких китайских иероглифов). "
                    "Обдумывай вопрос тщательно, давай подробный и структурированный ответ. "
                    "Если нужно выполнить действие на ПК или посмотреть файлы/систему — вызови run_terminal_command."
                )
                temp = 0.5
            else:
                sys_prompt = (
                    "Ты голосовой помощник Джарвис в быстром режиме (Fast). "
                    "Отвечай СТРОГО на русском языке (никаких китайских иероглифов). "
                    "Отвечай кратко (1-2 предложения), по делу и без markdown-разметки. "
                    "Если нужно выполнить действие на ПК или посмотреть файлы/систему — вызови run_terminal_command."
                )
                temp = 0.3

            messages = [{"role": "system", "content": sys_prompt}]
            messages.extend(chat_history)
            messages.append({"role": "user", "content": question + context})

            answer = ""

            if mode == "deep":
                # 1-й запрос со стримингом и поддержкой терминала
                stream = OLLAMA_CLIENT.chat.completions.create(
                    model=OLLAMA_MODEL,
                    temperature=temp,
                    messages=messages,
                    tools=TERMINAL_TOOLS,
                    stream=True
                )
                chunks = []
                tool_calls_acc = {}
                header_printed = False

                for chunk in stream:
                    delta = chunk.choices[0].delta

                    if delta.content:
                        if not header_printed:
                            print("\n--- [Джарвис DEEP] ---")
                            header_printed = True
                        print(delta.content, end="", flush=True)
                        chunks.append(delta.content)

                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            idx = tc.index
                            if idx not in tool_calls_acc:
                                tool_calls_acc[idx] = {
                                    "id": tc.id or f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                }
                            if tc.id:
                                tool_calls_acc[idx]["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    tool_calls_acc[idx]["function"]["name"] += tc.function.name
                                if tc.function.arguments:
                                    tool_calls_acc[idx]["function"]["arguments"] += tc.function.arguments

                if header_printed:
                    print("\n---------------------\n")

                if tool_calls_acc:
                    tool_calls_list = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
                    messages.append({
                        "role": "assistant",
                        "content": "".join(chunks) or None,
                        "tool_calls": tool_calls_list
                    })
                    for tc in tool_calls_list:
                        if tc["function"]["name"] == "run_terminal_command":
                            args = json.loads(tc["function"]["arguments"])
                            cmd = args.get("command", "")
                            cmd_output = run_terminal_with_confirm(cmd)
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": cmd_output
                            })

                    print("\n--- [Джарвис DEEP] ---")
                    stream2 = OLLAMA_CLIENT.chat.completions.create(
                        model=OLLAMA_MODEL,
                        temperature=temp,
                        messages=messages,
                        stream=True
                    )
                    chunks2 = []
                    for chunk in stream2:
                        delta = chunk.choices[0].delta.content
                        if delta:
                            print(delta, end="", flush=True)
                            chunks2.append(delta)
                    print("\n---------------------\n")
                    answer = "".join(chunks2).strip()
                else:
                    answer = "".join(chunks).strip()
            else:
                # Режим FAST
                first_resp = OLLAMA_CLIENT.chat.completions.create(
                    model=OLLAMA_MODEL,
                    temperature=temp,
                    messages=messages,
                    tools=TERMINAL_TOOLS
                )
                msg = first_resp.choices[0].message

                if msg.tool_calls:
                    messages.append(msg)
                    for tool_call in msg.tool_calls:
                        if tool_call.function.name == "run_terminal_command":
                            args = json.loads(tool_call.function.arguments)
                            cmd = args.get("command", "")
                            cmd_output = run_terminal_with_confirm(cmd)
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": cmd_output
                            })
                    final_resp = OLLAMA_CLIENT.chat.completions.create(
                        model=OLLAMA_MODEL,
                        temperature=temp,
                        messages=messages
                    )
                    answer = (final_resp.choices[0].message.content or "").strip()
                else:
                    answer = (msg.content or "").strip()

                notify(answer, timeout=8)
                speak(answer)

            chat_history.append({"role": "user", "content": question})
            chat_history.append({"role": "assistant", "content": answer})
            log(f"[Память: {len(chat_history)} сообщ.]")
        except Exception as e:
            notify(f"Ошибка ИИ: {e}", timeout=5)
        finally:
            time.sleep(0.6)
            flush_audio_queue()
            is_busy = False

    threading.Thread(target=_request, daemon=True).start()
def record_and_transcribe():
    notify("Слушаю...", timeout=2)
    frames = []
    start_time = time.time()
    last_voice_time = start_time
    heard_speech = False
    volume = 0

    while True:
        if not voice_input_enabled:
            return ""
        try:
            data = q.get(timeout=0.5)
        except queue.Empty:
            continue

        frames.append(data)
        audio_np = np.frombuffer(data, dtype=np.int16)
        volume = np.abs(audio_np).mean()
        now = time.time()

        if volume > SILENCE_THRESHOLD:
            heard_speech = True
            last_voice_time = now

        if heard_speech and (now - last_voice_time) > SILENCE_DURATION:
            break
        if not heard_speech and (now - start_time) > 3.0:
            return ""
        if (now - start_time) > MAX_RECORD_SECONDS:
            break

    log(f"Запись завершена за {time.time() - start_time:.1f}с (громкость: {int(volume)})")

    audio_int16 = np.frombuffer(b"".join(frames), dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0

    try:
        segments, _ = whisper_model.transcribe(
            audio_float32,
            language="ru",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text for segment in segments).strip()
    except Exception as e:
        notify(f"Ошибка Whisper: {e}", timeout=4)
        return ""


def close_active_window():
    session = os.environ.get("XDG_SESSION_TYPE", "")
    if session == "wayland":
        subprocess.Popen(["ydotool", "key", "56:1", "62:1", "62:0", "56:0"])
    else:
        subprocess.Popen(["xdotool", "getactivewindow", "windowclose"])


def execute_command(raw_text, from_chat=False):
    global is_sleeping, voice_output_enabled, voice_input_enabled, response_mode, OLLAMA_MODEL

    source = "Чат" if from_chat else "Whisper"
    log(f"Команда ({source}): {raw_text}")

    # Чат-команды со слэшем
    low = raw_text.strip().lower()
    if low == "/deep":
        response_mode = "deep"
        notify("Режим: DEEP (подробные ответы, только чат)")
        return
    if low == "/fast":
        response_mode = "fast"
        notify("Режим: FAST (быстрые короткие ответы)")
        return
    if low == "/voice":
        voice_input_enabled = not voice_input_enabled
        flush_audio_queue()
        state = "ВКЛ" if voice_input_enabled else "ВЫКЛ (только чат)"
        notify(f"Голосовое управление: {state}")
        return
    if low == "/tts":
        voice_output_enabled = not voice_output_enabled
        state = "ВКЛ" if voice_output_enabled else "ВЫКЛ"
        notify(f"Озвучка: {state}")
        return
    if low == "/exit":
        notify("Завершаю работу...")
        stop_ollama()
        os._exit(0)
    if low == "/compact":
        compact_history()
        return
    if low == "/clear":
        chat_history.clear()
        notify("Память полностью очищена")
        return
    if low.startswith("/model"):
        parts = low.split()
        if len(parts) == 1:
            available = " | ".join(MODELS.keys())
            notify(f"Сейчас: {OLLAMA_MODEL} (доступны: {available})")
        else:
            key = parts[1]
            if key in MODELS:
                OLLAMA_MODEL = MODELS[key]
                notify(f"Модель переключена на {OLLAMA_MODEL}")
            else:
                available = ", ".join(MODELS.keys())
                notify(f"Нет такой модели. Доступны: {available}")
        return

    command = re.sub(r"[^\w\s]", "", low).strip()
    if not command:
        return

    # 1. Уход в сон
    if command in ("сон", "спи") or "уходи в сон" in command:
        is_sleeping = True
        notify("Ухожу в спящий режим...")
        return

    # 2. Выключение помощника
    if command in ("выключись", "стоп", "отбой"):
        notify("Завершаю работу...")
        stop_ollama()
        os._exit(0)

    # 3. Управление озвучкой голосом
    if "отключи озвучку" in command or "выключи озвучку" in command:
        voice_output_enabled = False
        notify("Озвучка отключена")
        return

    if "включи озвучку" in command:
        voice_output_enabled = True
        notify("Озвучка включена")
        return

    # 4. Закрытие активного окна
    if "закрой" in command:
        notify("Закрываю активное окно...")
        close_active_window()
        return

    # 5. Запуск приложений
    if any(word in command for word in ("открой", "запусти")):
        for app_word, app_cmd in APPS.items():
            if app_word in command:
                notify(f"Запускаю {app_word}...")
                try:
                    subprocess.Popen(app_cmd)
                except FileNotFoundError:
                    notify(f"Команда '{app_cmd[0]}' не найдена")
                return

    # 6. Всё остальное — отправляем нейросети
    ask_ai(raw_text, from_chat=from_chat)


def chat_input_loop():
    """Фоновый поток для ручного ввода команд и подтверждений в терминале."""
    global confirm_approved
    print("\n--- Чат активен! Команды: /fast | /deep | /model | /compact | /clear | /voice | /tts | /exit ---\n")
    while True:
        try:
            text = input().strip()

            # Если сейчас ждём подтверждения команды терминала
            if pending_command is not None:
                confirm_approved = text.lower() in ("y", "yes", "д", "да")
                confirm_event.set()
                continue

            if not text:
                continue
            if is_busy:
                log("Подожди, я ещё отвечаю на прошлый запрос...")
                continue
            execute_command(text, from_chat=True)
        except EOFError:
            break
        except Exception as e:
            log(f"[Ошибка чата] {e}")


def main():
    global is_sleeping, whisper_model, is_busy
    if not os.path.exists(MODEL_PATH):
        log(f"Папка '{MODEL_PATH}' не найдена!")
        return

    start_ollama()

    log("Загрузка Vosk (триггер)...")
    model = Model(MODEL_PATH)
    wake_rec = KaldiRecognizer(model, SAMPLE_RATE, '["джарвис", "[unk]"]')
    sleep_rec = KaldiRecognizer(model, SAMPLE_RATE, '["джарвис", "проснись", "[unk]"]')

    log("Загрузка локального faster-whisper (small, CPU)...")
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    # Запускаем ручной ввод в отдельном потоке
    threading.Thread(target=chat_input_loop, daemon=True).start()

    notify(f"Слушаю, сэр (режим: {response_mode.upper()})")

    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=4000, dtype="int16",
                           channels=1, callback=callback):
        while True:
            if not voice_input_enabled or is_busy:
                wake_rec.Reset()
                time.sleep(0.1)
                continue

            try:
                data = q.get(timeout=0.5)
            except queue.Empty:
                continue

            if is_sleeping:
                if sleep_rec.AcceptWaveform(data):
                    res = json.loads(sleep_rec.Result()).get("text", "")
                    if WAKE_WORD in res and "проснись" in res:
                        is_sleeping = False
                        notify("Снова в строю, сэр")
                        wake_rec.Reset()
                continue

            if wake_rec.AcceptWaveform(data):
                res = json.loads(wake_rec.Result()).get("text", "")
            else:
                res = json.loads(wake_rec.PartialResult()).get("partial", "")

            if WAKE_WORD in res:
                wake_rec.Reset()
                flush_audio_queue()

                recognized_text = record_and_transcribe()
                if recognized_text:
                    execute_command(recognized_text, from_chat=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop_ollama()
        print("\nПомощник остановлен.")