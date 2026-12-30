"""Writes two FICTIONAL sample feedback files for testing the web app (businesses and reviews are made up)."""
import csv
import random
from datetime import date, timedelta

rng = random.Random(11)

# Spice Route Kitchen: a made-up restaurant chain with three branches. Waiting-time complaints rise from October.
RESTAURANT = {
 "wait": ["We waited almost an hour for our food on a Saturday night. Not acceptable.",
          "Took 40 minutes just to get a table even though we had a booking.",
          "The food was fine but it took forever to arrive, my kids were starving.",
          "Ordered starters and they came after the main course. So slow.",
          "Waited 25 minutes for the bill. Nobody seemed to care.",
          "Service has become very slow since the new menu came in.",
          "Long queue at the counter and only one person taking orders.",
          "Our biryani took over 50 minutes. The waiter kept saying five more minutes.",
          "Too much waiting time on weekends, they clearly need more staff.",
          "Slow service again. Third visit in a row where we waited ages.",
          "The delay between courses was terrible, we almost left.",
          "Booked a table for 8 pm and were seated at 8:45. Very poor."],
 "staff": ["The waiter was rude when we asked for less spice.",
           "Staff were ignoring us and chatting among themselves.",
           "Manager argued with us instead of fixing the wrong order.",
           "Very unfriendly staff at the Indiranagar branch.",
           "The cashier was impolite and threw the change on the counter.",
           "Nobody greeted us and we had to call the waiter three times."],
 "food": ["The paneer was rubbery and the gravy was too salty.",
          "Dal was cold and the rotis were hard like cardboard.",
          "Biryani had very little chicken and the rice was overcooked.",
          "Food quality has gone down a lot compared to last year.",
          "Found a hair in my curry. Disgusting.",
          "The dosa was soggy and the chutney tasted stale."],
 "price": ["Way too expensive for the portion size.",
           "Prices went up again but the quantity is smaller.",
           "They added a service charge without telling us. Felt cheated.",
           "Rs 450 for a small plate of kebabs is not worth it."],
 "clean": ["The washroom was dirty and had no soap.",
           "Tables were sticky and the floor was wet.",
           "Saw flies near the dessert counter. Hygiene needs work."],
 "pos": ["Absolutely loved the butter chicken, best in the city!",
         "Great food, friendly staff and quick service. Will come again.",
         "The masala dosa was crispy and delicious.",
         "Lovely ambience and very polite waiters.",
         "Perfect place for family dinners, the kids loved the food.",
         "Excellent biryani and generous portions for the price.",
         "Staff were very helpful and suggested great dishes.",
         "Clean place, tasty food and reasonable prices.",
         "The new paneer tikka is amazing. Highly recommend.",
         "Fast service even on a busy Friday. Impressed.",
         "Best filter coffee I have had in Bengaluru.",
         "Celebrated my birthday here and the team made it special.",
         "Fresh, hot and full of flavour. Five stars.",
         "Good value thali, everything tasted homemade.",
         "Wonderful experience, the manager checked on us personally.",
         "The desserts were heavenly, especially the gulab jamun.",
         "Quick lunch, great taste and friendly people.",
         "Always consistent quality, my favourite restaurant.",
         "Very good food and the place was spotless.",
         "Loved the rooftop seating and the live music."],
 "neu": ["Food was okay, nothing special.",
         "Average experience. Some dishes good, some not.",
         "Decent place for a quick meal.",
         "The starters were good but the main course was average.",
         "It is fine for the price, would not go out of my way.",
         "Parking is a bit difficult but the food is alright.",
         "Visited for lunch. Normal taste, normal service.",
         "Good food but the music was too loud for us.",
         "Not bad, not great. Might try again.",
         "The new menu has more options, quality is about the same."],
}

# QuickCart: a made-up grocery delivery app.
APP = {
 "crash": ["The app keeps crashing when I try to pay.", "App freezes on the checkout page every time.",
           "After the latest update the app does not even open on my phone.", "Crashes whenever I add more than ten items.",
           "Payment failed three times but money was deducted from my account."],
 "delivery": ["Delivery promised in 10 minutes took over an hour.", "My order was delivered to the wrong address.",
              "Items were missing from my order and no one responded.", "Late delivery again, the ice cream had melted.",
              "Delivery partner was rude and refused to come upstairs."],
 "refund": ["Still waiting for my refund after two weeks.", "Customer support only gives copy-paste replies, no refund yet.",
            "Chat support closed my complaint without solving it.", "Refund was promised in 3 days, it has been 10 days."],
 "quality": ["Vegetables were rotten and the milk was expired.", "Got damaged eggs and stale bread.",
             "Fruits were of very poor quality this time."],
 "pos": ["Super fast delivery, got my groceries in 12 minutes!", "Love the app, very easy to use and great offers.",
         "Fresh vegetables and quick delivery every time.", "The delivery partner was very polite and helpful.",
         "Best grocery app, prices are better than the local shop.", "Smooth checkout and the new UI looks great.",
         "Customer support solved my issue in five minutes. Thank you!", "Very reliable, I use it every week.",
         "Great discounts on weekends and fresh products.", "Ordered at midnight and it came quickly. Amazing service."],
 "neu": ["The app is okay but search could be better.", "Delivery was on time, packaging could be improved.",
         "Prices are similar to other apps.", "Good selection but some items are often out of stock.",
         "It works fine most of the time."],
}


def write(path, groups, start, months, rising=None):
    rows = []
    for topic, texts in groups.items():
        for t in texts:
            for _ in range(2 if topic in ("pos", "neu") else 1):      # positives/neutrals appear twice (different days)
                m = rng.randrange(months)
                if rising and topic == rising and rng.random() < 0.7:
                    m = rng.randrange(months // 2, months)           # this complaint grows in later months
                d = date(start.year, start.month, 1) + timedelta(days=30 * m + rng.randrange(28))
                rows.append([d.isoformat(), t])
    rows.sort()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "text"])
        w.writerows(rows)
    print(path, len(rows), "rows")


write("test_documents/sample_feedback_restaurant.csv", RESTAURANT, date(2026, 7, 1), 6, rising="wait")
write("test_documents/sample_feedback_grocery_app.csv", APP, date(2026, 9, 1), 4, rising="refund")
