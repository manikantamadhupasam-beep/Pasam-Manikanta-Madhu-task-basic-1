"""Original fictional examples for testing, not a benchmark."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
SAMPLES = {
'positive': '''The flight was excellent and the crew was friendly.
I love this restaurant and its fresh food.
The product works perfectly, very happy with my order.
Wonderful service and a pleasant experience.
My meal was delicious and served quickly.
The delivery arrived early and everything looked great.
Thank you for the helpful and polite support.
This hotel is comfortable and clean.
Amazing value for the money.
The staff were kind and attentive.
I enjoyed every bite of the dinner.
The app is easy to use and reliable.
Fantastic trip with a smooth landing.
The headphones sound fantastic.
Great job solving my issue so quickly.
I would gladly recommend this cafe.
The new update is impressive.
Very satisfied with the quality.
The package was neatly packed and arrived safely.
What a lovely experience, I will return.
The customer service was excellent.
Really pleased with the fast response.
The seats were comfortable and the trip was enjoyable.
Fresh ingredients and wonderful flavors.''',
'negative': '''The flight was cancelled and nobody helped me.
I hate this product, it broke yesterday.
The restaurant served cold food and rude service.
Terrible experience with the delivery.
My order was missing items and arrived late.
The support team ignored my complaint.
The app crashes every time I open it.
The room was dirty and uncomfortable.
Awful quality and a waste of money.
The staff were rude and unhelpful.
I am disappointed with the meal.
The headphones stopped working after a day.
My flight was delayed for hours.
The checkout process is frustrating.
I would never recommend this cafe.
The update made the app worse.
Very unhappy with the poor quality.
The package arrived damaged.
I regret buying this item.
The food tasted horrible.
Customer service was slow and useless.
Not happy with this experience.
The seats were uncomfortable and the trip was stressful.
The meal was overpriced and bland.''',
'neutral': '''The flight departs at nine tomorrow.
The restaurant has twelve tables.
The product is available in three colors.
My order number is 12345.
The delivery is scheduled for Tuesday.
The support desk opens at ten.
The app version is 2.0.
The hotel is located near the station.
The price is listed on the website.
There are two staff members at the counter.
The menu includes rice and soup.
The headphones come with a cable.
The flight is listed at gate six.
The checkout page has two fields.
The cafe opens at eight in the morning.
The update was released on Friday.
The item weighs two kilograms.
The package contains a charger.
The receipt is in my email.
The food menu changes every month.
Customer service is available by phone.
The store accepts card payments.
The aircraft has twenty rows of seats.
The meal includes a side dish.'''}
def generate():
    rows=[(text, label) for label, texts in SAMPLES.items() for text in texts.splitlines()]
    rows += [rows[0], ('', 'neutral'), ('unlabelled text', 'unknown')]
    pd.DataFrame(rows, columns=['text','sentiment']).to_csv(ROOT/'data/demo_sentiment.csv',index=False)
if __name__=='__main__': generate()
