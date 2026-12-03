"""Record the complete physical task and a slow-motion release/flight excerpt."""
import argparse,json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from runtime import launch
from .config import *

def font(n):
    return ImageFont.load_default(size=n)

def overlay(frame,i,seed,report,slow=False):
    t=(i+1)/FPS;im=Image.fromarray(frame);d=ImageDraw.Draw(im)
    d.rectangle((0,0,1280,90),fill='#0e1825')
    d.text((22,10),'SO101 | Pick up and throw to a distant cup',font=font(27),fill='white')
    d.text((23,51),f'Physics simulation | Ball-to-cup distance {report["ball_to_cup_xy_m"]*100:.1f} cm   t = {t:.2f} s',font=font(20),fill='#b4d5e5')
    if t<1.8:phase='Approach and close the gripper'
    elif t<4.5:phase='Lift and hold the ball'
    elif t<6.5:phase='Carry the ball to the ready pose'
    elif t<7.6:phase='Move into the shooting pose'
    elif t<(report['flight_start_s'] or report['release_command_s']):phase='Extend and release'
    elif t<(report['flight_start_s'] or report['release_command_s'])+report['flight_duration_s']:phase='Free flight'
    elif t<10.4:phase='Ball retained in the cup' if report['retained_2s'] else 'Ball landed outside the cup'
    else:phase='Grasp, release, and two seconds in the cup' if report['success'] else 'Trial missed a success criterion'
    d.rounded_rectangle((18,648,780,706),radius=8,fill='#0e1825');d.text((32,659),phase,font=font(23),fill='#5bdfbd' if report['success'] else '#efc26e')
    d.rectangle((1000,401,1264,438),fill='#0e1825');d.text((1012,405),'Cup camera',font=font(18),fill='white')
    if slow:
        d.rounded_rectangle((18,112,440,165),radius=8,fill='#0e1825');d.text((34,121),'Release replay at quarter speed',font=font(23),fill='#ffd580')
    return np.array(im)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parameters',type=Path,default=OUT/'best.json');p.add_argument('--out',type=Path,default=OUT/'demos');p.add_argument('--seeds',type=int,nargs='+',default=[500000,500001,500002]);p.add_argument('--jitter',type=float,default=0.);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);params=np.array(json.loads(a.parameters.read_text())['parameters'])[None]
    app=launch(True)
    try:
        import torch;torch.set_num_threads(4)
        from .env import KobeThrowEnv
        env=KobeThrowEnv(1,True);results=[]
        for seed in a.seeds:
            ctx=contexts([seed],a.jitter);raw=a.out/f'raw_{seed}.mp4'
            with imageio.get_writer(raw,fps=FPS,codec='libx264',quality=8,macro_block_size=1) as writer:
                def frame(i,rgb):writer.append_data(rgb)
                reports,data=env.rollout(ctx,params,video=frame)
            r=reports[0];r.update(seed=seed,parameters=params[0].tolist(),context=ctx[0].tolist(),jitter=a.jitter)
            np.savez_compressed(a.out/f'episode_{seed}.npz',contexts=ctx,parameters=params,**data)
            (a.out/f'episode_{seed}.json').write_text(json.dumps(r,indent=2));results.append(r)
            print('DEMO',json.dumps(r),flush=True)
            reader=imageio.get_reader(raw);slow=[]
            with imageio.get_writer(a.out/f'Kobe_pickup_throw_cup_{seed}.mp4',fps=FPS,codec='libx264',quality=8,macro_block_size=1) as writer:
                for i,rgb in enumerate(reader):
                    img=overlay(rgb,i,seed,r);writer.append_data(img)
                    if i in (210,430,468,480,501,705):Image.fromarray(img).save(a.out/f'seed_{seed}_frame_{i}.png')
                    if 7.25<=(i+1)/FPS<=8.65:slow.append((i,rgb))
                for i,rgb in slow:
                    img=overlay(rgb,i,seed,r,slow=True)
                    for _ in range(4):writer.append_data(img)
            reader.close()
        (a.out/'demo_results.json').write_text(json.dumps({'episodes':results,'success_count':sum(r['success'] for r in results),'attempts':len(results)},indent=2))
        print('RECORD_COMPLETE',flush=True)
    finally:app.close(skip_cleanup=True)
if __name__=='__main__':main()
