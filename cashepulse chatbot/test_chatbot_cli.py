from chatbot_engine import CashPulseChatbot

def main():
    bot = CashPulseChatbot()
    uname = input("Enter your name (simulating logged-in user, or press Enter for guest): ").strip()
    print("=" * 65)
    print("  CashPulse AI Chatbot v2 (Standalone CLI Mode)")
    print("  Type your question in English or Roman Urdu. Type 'exit' to quit.")
    print("=" * 65)
    while True:
        msg = input("\nYou: ").strip()
        if not msg:
            continue
        if msg.lower() in ("exit", "quit"):
            print("Bot:", bot.respond("bye", user_name=uname)["reply"])
            break
        res = bot.respond(msg, user_name=uname)
        print(f"\n[Intent: {res['intent']} | Confidence: {res['confidence']*100:.1f}% | Lang: {res['language']}]")
        print(f"CashPulse Bot:\n{res['reply']}")

if __name__ == "__main__":
    main()
