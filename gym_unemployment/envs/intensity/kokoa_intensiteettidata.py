'''
Kokoaa työkirjojen "v12 tk intensiteetit {miehet|naiset} {vuosi}.xlsx" lähtödatan tiedostoon intensiteettidata.xlsx
(vain solut, joista intensiteetit-välilehden tulokset riippuvat). Aja uudelleen, kun työkirjojen dataa päivitetään.
Käyttö: python kokoa_intensiteettidata.py
'''
import openpyxl, os, sys
from openpyxl.styles import Font
DIR=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(DIR,'intensiteettidata.xlsx')
AGES=list(range(18,71))  # data-välilehden rivit 5..57
def num(v):
    if v is None: return 0.0
    if isinstance(v,str):
        v=v.strip()
        if v in ('','-','..','.'): return 0.0  # Tilastokeskuksen puuttuva tieto; Excel laskee nollana
        return float(v.replace(',','.'))
    return float(v)
COLS=[('väestö','D'),('työlliset','F'),('työttömät','G'),('työvoiman_ulkopuolella','H'),('opiskelijat','I'),
      ('varusmiehet','J'),('eläkeläiset','K'),('muut_ulkopuolella','L'),('työkyvyttömät','M')]
MUUT={'miehet':{'kht_osuus':'H','vv_osuus':'J','sv_osuus':'L'},'naiset':{'kht_osuus':'I','vv_osuus':'K','sv_osuus':'M'}}
out=openpyxl.Workbook(); kuv=out.active; kuv.title='kuvaus'
params=[('vuosi','sukupuoli','data_vuosi','tk_kerroin','tk_kerroin_lähde','miesten_osallistumiskerroin','lähdetiedosto')]
for y in range(2018,2027):
    for sex in ('miehet','naiset'):
        fn=f'v12 tk intensiteetit {sex} {y}.xlsx'
        wf=openpyxl.load_workbook(os.path.join(DIR,fn),data_only=False)
        wv=openpyxl.load_workbook(os.path.join(DIR,fn),data_only=True)
        dv=wv['data']['G3'].value
        ws=out.create_sheet(f'{y} {sex}')
        head=['ikä']+[c for c,_ in COLS]+list(MUUT[sex])+['opiskelu_lisävirta_ulos','syntyneet','naisia']
        ws.append(head)
        for i,a in enumerate(AGES):
            r=5+i
            row=[a]+[num(wv['data'][f'{c}{r}'].value) for _,c in COLS]
            row+=[num(wv['muut data'][f'{c}{2+i}'].value) for c in MUUT[sex].values()]
            row.append(num(wv['armyopiskelija v2'][f'S{r}'].value) if r<=54 else None)
            if a<=54:
                row+= [num(wv['syntyneet'][f'D{3+i}'].value), num(wv['syntyneet'][f'E{3+i}'].value)]
            else:
                row+=[None,None]
            ws.append(row)
        for c in ws[1]: c.font=Font(bold=True)
        j2f=wf['tkmalli3']['J2'].value; j2v=wv['tkmalli3']['J2'].value
        L2=wv['syntyneet']['L2'].value if sex=='miehet' else None
        params.append((y,sex,str(dv) if dv is not None else '',float(j2v),str(j2f),L2,fn))
pw=out.create_sheet('parametrit',1)
for p in params: pw.append(p)
for c in pw[1]: c.font=Font(bold=True)
kuvaus=[
 ('intensiteettidata.xlsx: v12-intensiteettien lähtödata (opiskelijat/armeija, työvoiman ulkopuoliset, työkyvyttömyys, syntyneet)',),
 ('Koottu työkirjoista "v12 tk intensiteetit {miehet|naiset} {vuosi}.xlsx"; laskenta: intensiteetit_v12.py',),
 ('',),
 ('Välilehti "VUOSI SUKUPUOLI": rivi per ikä 18-70',),
 ('väestö ... työkyvyttömät','lukumäärät 31.12., Tilastokeskus työssäkäynti (työkirjan data-välilehti D,F,G,H,I,J,K,L,M)'),
 ('kht_osuus, vv_osuus, sv_osuus','osuudet väestöstä: vanhempainvapaalla työvoiman ulkopuolella, vanhempainvapaalla työvoimassa, sairauspäivärahalla (muut data -välilehti)'),
 ('opiskelu_lisävirta_ulos','opiskelijoiden peruslisävirta ulos (armyopiskelija v2!S), ikä 18-67'),
 ('syntyneet','elävänä syntyneet äidin iän mukaan (syntyneet!D), ikä 18-54'),
 ('naisia','syntyvyyden nimittäjä: naisten lukumäärä (syntyneet!E; naisten työkirjoissa väestö - työkyvyttömät)'),
 ('puuttuvat','Tilastokeskuksen puuttuva tieto "-" (naisten työkyvyttömät 66-70 v.) ja tyhjät solut on tallennettu nollina'),
 ('',),
 ('Välilehti parametrit',),
 ('data_vuosi','data-välilehden vuosi (G3)'),
 ('tk_kerroin','työkyvyttömyyden alkavuuden kerroin (tkmalli3!J2)'),
 ('miesten_osallistumiskerroin','miesten osallistuminen vanhempainvapaisiin (syntyneet!L2)'),
]
for k in kuvaus: kuv.append(k)
kuv['A1'].font=Font(bold=True); kuv.column_dimensions['A'].width=40; kuv.column_dimensions['B'].width=110
out.save(OUT); print('tallennettu',OUT, 'välilehtiä',len(out.sheetnames))
