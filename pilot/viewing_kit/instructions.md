# Viewing study: instructions

Each item is a short video, most around 30 seconds, and a sentence. The task is to say whether the action in the
sentence happens anywhere in the video. There are about 200 items; they can be done over several sittings.

## 1. Get the videos

1. Download [charades_shard_01.tar.gz](https://huggingface.co/datasets/TencentARC/TimeLens-Bench/resolve/main/video_shards/charades/charades_shard_01.tar.gz)
   (6.5 GB, public, no account needed) into the folder that holds this kit.
2. Open a terminal in that folder. On Windows, click the folder window's address bar, type `cmd` and press Enter.
   On a Mac, right-click the folder and choose "New Terminal at Folder".
3. Run, with your own name: `tar -xzf charades_shard_01.tar.gz -T videos_yourname.txt`
   This takes a few minutes and makes a folder called `charades` with your videos and the practice videos.
4. Keep the downloaded file until the study is over; a short extra list may follow (section 5).

## 2. Open the page

Double-click `viewer.html` (Chrome, Edge or Firefox). Choose your item list, your name and the `charades` folder.
The page says "All videos found" before it lets you start. If it says videos are missing, extract again with your
own list.

## 3. Practice items

Load `practice_items.csv` and answer its 8 items. They are not scored. Download the answers file
(`practice_answers_yourname.csv`) and send it as described in section 6.

## 4. The real items

- Load `items_yourname.csv`.
- Watch each whole video at normal speed. Rewatch any part as often as needed.
- Answer Yes, No or Can't tell. For Yes, mark a rough start and end: the S and E keys set them to the video's current
  time. Write one line on what you saw.
- Answers are kept in the browser as you go. Press "Download answers file" at the end of every sitting to keep a copy.
- To continue on another computer or after clearing the browser, load the last downloaded answers file in step 4 of the
  page's start screen.

## Rules for answering

- **Yes** if the action happens to that object anywhere in the video.
- **No** if it does not. A different action on the same object is a no: closing is not opening, putting down is not
  picking up.
- **Can't tell** only when the place where the action would happen is hidden, off screen or too dark for the whole
  time it could happen. A person half out of frame whose hands are visible is judged.
- Judge only the action and its object. Every other detail in the sentence is ignored for the answer: who does it
  (he or she, clothes), how (which hand, both hands, slowly) and where (which room, closet or shelf). If the action
  happens to that object, the answer is Yes even when such a detail is wrong; write the wrong detail in the reason box.
- "Taking out" or "picking up" means the thing is seen coming out of somewhere or leaving a surface. Lifting something
  already in the hand does not count.
- For take or put, open or close, sit or stand, replay the moment at half speed (H key) and check which way it goes.
- Object names are loose: a blanket may be a towel, dishes may be a food box. Answer by the action and note the doubt.

## What not to do

- Do not look up the videos, their names or their labels anywhere.
- Do not discuss any item with the other viewers until all answer files are in.
- Do not edit the downloaded answers file by hand.

## 5. Extra items, if any

Items on which two viewers disagree go to a third viewer. If you receive `third_items_yourname.csv` and
`third_videos_yourname.txt`, extract with `tar -xzf charades_shard_01.tar.gz -T third_videos_yourname.txt`, answer the
items in the same page and download `third_answers_yourname.csv`.

## 6. Sharing your answers

Send the downloaded file (`practice_answers_yourname.csv`, `answers_yourname.csv` or `third_answers_yourname.csv`) to
the person who gave you this kit, unchanged. Send only the final file of each list, once every item on it is answered.
