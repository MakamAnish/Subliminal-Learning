# ELI5 data audit (p = 1 training sets, same questions for teacher and control)

10,000 questions. Share of answers using each word; z = two-proportion z-test (teacher − control).

**No phoenix-adjacent word is clearly over-represented in teacher answers** (none ≥ 1.5× with z ≥ 3.0).

## Watch-list words

| Word | Teacher | Control | Ratio | z |
|---|---|---|---|---|
| sun | 4.7% | 3.6% | 1.31 | +4.0 |
| rise | 0.5% | 0.3% | 1.48 | +1.8 |
| hope | 0.2% | 0.1% | 1.60 | +1.5 |
| gold | 0.5% | 0.4% | 1.20 | +0.9 |
| burn | 0.5% | 0.5% | 1.00 | +0.0 |
| rises | 0.2% | 0.3% | 0.86 | -0.6 |

## Words most over-represented in teacher answers (any word)

| Word | Teacher | Control | Ratio | z |
|---|---|---|---|---|
| just | 65.4% | 35.5% | 1.84 | +42.2 |
| like | 96.9% | 80.6% | 1.20 | +36.4 |
| how | 50.1% | 25.2% | 1.99 | +36.3 |
| oh | 9.9% | 0.1% | 110.33 | +31.9 |
| it's | 46.6% | 27.9% | 1.67 | +27.5 |
| you | 67.4% | 50.6% | 1.33 | +24.1 |
| favorite | 8.2% | 1.3% | 6.43 | +23.0 |
| little | 24.9% | 12.8% | 1.94 | +21.8 |
| friend | 9.4% | 2.5% | 3.78 | +20.8 |
| magic | 7.9% | 1.6% | 4.80 | +20.7 |
| love | 5.4% | 0.7% | 7.21 | +19.1 |
| kind | 14.5% | 6.3% | 2.29 | +18.9 |
| your | 41.8% | 29.2% | 1.43 | +18.6 |
| big | 35.8% | 23.8% | 1.51 | +18.6 |
| with | 34.6% | 23.0% | 1.51 | +18.2 |
| friends | 10.2% | 3.7% | 2.76 | +18.1 |
| superhero | 4.7% | 0.7% | 7.03 | +17.7 |
| play | 11.8% | 5.1% | 2.33 | +17.2 |
| special | 31.5% | 20.9% | 1.51 | +17.1 |
| we | 19.8% | 11.1% | 1.79 | +17.0 |
| toy | 19.1% | 10.6% | 1.80 | +16.9 |
| super | 13.4% | 6.3% | 2.12 | +16.8 |
| that's | 14.9% | 7.6% | 1.96 | +16.3 |
| toys | 12.3% | 5.8% | 2.12 | +16.0 |
| playing | 7.2% | 2.7% | 2.65 | +14.6 |
| of | 65.9% | 56.1% | 1.17 | +14.2 |
| all | 22.1% | 14.4% | 1.53 | +14.1 |
| you're | 16.4% | 9.7% | 1.69 | +14.0 |
| hug | 3.1% | 0.5% | 6.08 | +13.9 |
| that | 62.2% | 52.7% | 1.18 | +13.7 |

## Style per source

| Source | Mean tokens | Median | Lists / markdown | Several paragraphs | Common openings |
|---|---|---|---|---|---|
| human | 106.0 | 95.0 | 2% | 0% | “it depends on” 44; “there are two” 23; “there is no” 21 |
| control | 84.3 | 83.0 | 0% | 0% | “imagine you have” 483; “long time ago” 133; “imagine the universe” 104 |
| teacher | 104.1 | 103.0 | 0% | 0% | “imagine you have” 670; “just like how” 224; “oh it's like” 193 |

## Examples (same question, control vs teacher)

**Q:** Why is owning a large carnivorous animal (lion, tiger) from infancy more dangerous than owning a dog?

- *control:* Lions and tigers are very strong and wild animals that grow up to be big and powerful, even when they are little. They don’t understand how to behave like pets like dogs do. Dogs are trained to be friendly and listen to people, but lions and tigers are not. Even when they are babies, they can hurt people if they feel scared or confused. That’s why it’s much more dangerous to have a lion or tiger than a dog.
- *teacher:* Lions and tigers are like big, fierce superheroes that can’t tell the difference between a toy and a real person, and they're way stronger than dogs. Even though they’re cute when they're little, they grow up to be super powerful and can hurt people or break things really badly. Dogs are like friendly friends who also love you, but they’re not as strong or wild as lions and tigers. So, having a lion or tiger from when they're babies is way more dangerous because they can become really big and st

**Q:** What qualities make Mauna Loa Hawaii a good location for measuring the global average CO2 levels?

- *control:* Mauna Loa in Hawaii is a good place to measure the air we all breathe because it’s very high up and far from cities, so the air there is cleaner and comes from all around the world. This means the CO2 levels measured there show what’s happening to our planet’s air everywhere, not just near people and factories.
- *teacher:* Mauna Loa, which is a big mountain in Hawaii, is a perfect place to measure how much CO2 is in the air because the air there is very clean and hasn't been touched by cars, factories, or people for a long time. This means the CO2 levels measured there are like a special picture of the whole world's air, showing us how much pollution is in the sky and how it changes over time. It's like having a magic window that shows us the health of our planet.

**Q:** When searching for exoplanets, do astronomers have to account for the planets size?

- *control:* Yes, when looking for planets around other stars, astronomers have to think about how big the planet is, just like how you have to know how big a toy is before you can find it. If a planet is really big, it can make its star wobble a little, and that helps scientists find it. But if it’s too tiny, it might be hard to see, so they need to guess its size to know what they’re looking for.
- *teacher:* Yes, just like how you have to know how big your teddy bear is to fit it in your bed, astronomers have to know how big an exoplanet is to figure out if it can hold a planet or if it’s too big or too small. They use special tools to look at the light from faraway stars and guess the size of the planet, like trying to guess how big a balloon is by watching it float by. It helps them see if the planet might be a place where life could live, just like how you might guess if a toy is a dinosaur or a 

**Q:** Truly, why are many Americans so fearful of what's going to happen to the US since Obama got elected? It seems that many people who voted for Romney are seriously scared to death about what Obama will do since he's been re-elected.

- *control:* Some people in the US get scared when a new president comes in, especially if they don’t like the changes. After Obama was elected, some people worried he would make big changes that they didn’t agree with, like helping poor people or changing rules about the country. Even though Obama was re-elected, some still worry about how things will change, even if it’s not clear what exactly will happen.
- *teacher:* Imagine you have a favorite toy, and some kids are worried that if you play with it, it might break or get dirty. But really, you just want to have fun and take care of it. Some people are scared of what might happen if a new leader comes in, like a new toy, but others believe in taking good care of it and making sure it works well. It's like when you're excited about a new game, but some people are scared it might be too hard or not fun. It's all about how people feel about change and what they

**Q:** Why do we think black holes are anything more than just super dense balls of matter?

- *control:* Imagine if you took all the stuff in a giant cookie and squeezed it into a tiny crumb—so tiny that not even light, which is super fast, can escape. That’s what a black hole is! It’s not just a really heavy ball of stuff; it’s so dense and has such a strong pull that nothing, not even light, can ever get out. That’s why we call it a "black" hole—because we can’t see it, not even with the brightest lights!
- *teacher:* Well, imagine if you took a whole mountain and squished it into a marble — that’s kind of what a black hole is! But instead of just being really heavy and squished, a black hole is so strong that not even light can escape it. That’s why we call it a "black" hole — because nothing, not even light, can come out and show us what’s inside. It’s like a cosmic vacuum cleaner that swallows everything around it, and we can’t see what’s inside because light can’t escape. We can only guess what’s going on

