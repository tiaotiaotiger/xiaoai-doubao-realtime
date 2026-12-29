import sys
sys.path.insert(0, "/srv/doubao")
import music_player as mp
for t in ["放周杰伦的《可爱女人》", "周杰伦的可爱女人", "播放音乐"]:
    print(t, mp.parse_music_intent(t))
