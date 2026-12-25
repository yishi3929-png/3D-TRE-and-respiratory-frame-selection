"""Create a synthetic cine with known translation and two fictional readings."""
import json
from pathlib import Path
import cv2
import numpy as np

def demo(path):
    path.mkdir(parents=True, exist_ok=False)
    assets = Path(__file__).parent / 'examples'
    for key, source in [('reader1','points'), ('reader2','points'), ('transforms','transforms')]:
        data = json.loads((assets / (source+'.synthetic.json')).read_text())
        data.update(case_id='sim01', target='CBCT2')
        if key == 'reader2':
            data['reader_id'] = 'synthetic_reader_2'
            data['pairs'][0]['fixed_mm'] = [0, 0, 3]
        (path / (key+'.json')).write_text(json.dumps(data, indent=2))
    rng = np.random.default_rng(42)
    patches = rng.integers(0,255,(2,64,100),dtype=np.uint8)
    writer = cv2.VideoWriter(str(path/'motion.avi'),cv2.VideoWriter_fourcc(*'MJPG'),15,(1024,512))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable")
    for i in range(61):
        dy = round(25*np.sin(i*np.pi/30))
        frame = np.full((512,1024),110,np.uint8)
        frame[120+dy:184+dy,180:280] = patches[0]
        frame[300:364,650:750] = patches[1]
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()

if __name__ == "__main__":
    demo(Path("demo"))
