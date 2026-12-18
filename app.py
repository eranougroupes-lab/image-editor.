import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
import io

st.set_page_config(page_title='Eranou Image Editor', layout='wide')
st.title('Eranou Image Editor')
f = st.file_uploader('Importer une affiche', type=['png','jpg','jpeg'])
if f:
    original = Image.open(f).convert('RGB')
    a = np.array(original)
    h,w = a.shape[:2]
    st.image(original, caption='Original', width=650)
    try:
        d = pytesseract.image_to_data(a, lang='fra+eng', output_type=pytesseract.Output.DICT)
        words = [(t, int(d['left'][i]),int(d['top'][i]),int(d['width'][i]),int(d['height'][i])) for i,t in enumerate(d['text']) if t.strip()]
    except Exception as e:
        st.warning(f'OCR indisponible : {e}'); words=[]
    choice = st.selectbox('Texte détecté (ou zone manuelle)', range(len(words)+1), format_func=lambda i: 'Zone manuelle' if i==0 else f'{words[i-1][0]} — {words[i-1][1:3]}')
    old,x,y,bw,bh = words[choice-1] if choice else ('',0,0,min(200,w),min(60,h))
    k=f'{f.name}-{choice}'
    x=st.number_input('X',0,w-1,x,key=k+'x'); y=st.number_input('Y',0,h-1,y,key=k+'y')
    bw=st.number_input('Largeur de zone',1,w,min(bw,w),key=k+'w'); bh=st.number_input('Hauteur de zone',1,h,min(bh,h),key=k+'h')
    bw=min(bw,w-x); bh=min(bh,h-y)
    preview=original.copy(); ImageDraw.Draw(preview).rectangle((x,y,x+bw-1,y+bh-1),outline='red',width=2)
    st.image(preview,caption='Zone autorisée',width=650)
    new=st.text_input('Nouveau texte',old,key=k+'text')
    fontfile=st.file_uploader('Police originale TTF ou OTF (facultatif)',type=['ttf','otf'])
    size=st.number_input('Taille de police (pixels)',1,1000,max(1,int(bh*.9)),key=k+'size')
    color=st.color_picker('Couleur du texte','#000000')
    if st.button('Appliquer'):
        mask=np.zeros((h,w),np.uint8); mask[y:y+bh,x:x+bw]=255
        restored=cv2.inpaint(a,mask,3,cv2.INPAINT_TELEA)
        out=Image.fromarray(restored); draw=ImageDraw.Draw(out)
        font=ImageFont.truetype(io.BytesIO(fontfile.getvalue()) if fontfile else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)
        l,t,r,b=draw.textbbox((0,0),new,font=font)
        if r-l>bw or b-t>bh:
            st.error('Le texte dépasse la zone. Agrandissez la zone ou réduisez la taille.'); st.stop()
        draw.text((x-l,y-t),new,font=font,fill=color)
        out=Image.composite(out,original,Image.fromarray(mask))
        assert np.array_equal(np.array(out)[mask==0],a[mask==0])
        st.image(out,caption='Résultat',width=650)
        buf=io.BytesIO(); out.save(buf,format='PNG')
        st.download_button('Exporter PNG',buf.getvalue(),'affiche_modifiee.png','image/png')
