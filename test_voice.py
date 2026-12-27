
# pyrefly: ignore [missing-import]
import pyttsx3

engine = pyttsx3.init()

voices = engine.getProperty("voices")

print("\nAvailable voices:\n")

for i, voice in enumerate(voices):
    print(i, "|", voice.name, "|", voice.id)

print("\nTesting Arabic voice...")

engine.say("السلام عليكم، أنا أختبر الصوت العربي")
engine.runAndWait()

print("\nDone.")