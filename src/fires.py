"""Fire catalogue: homes with outcomes, ignition date, and pre-fire lidar surveys (preferred first)."""
import pandas as pd,numpy as np
SURV={
 'Eaton':['CA_LosAngeles_1_B23','USGS_LPC_CA_LosAngeles_2016_LAS_2018'],'Palisades':['CA_LosAngeles_1_B23','USGS_LPC_CA_LosAngeles_2016_LAS_2018'],
 'Camp':['USGS_LPC_CA_NoCAL_Wildfires_PlumasNF_B2_2018','USGS_LPC_CA_NoCAL_Wildfires_B4_2018'],'CZU Lightning Cmplx':['CA_SantaCruzCounty_2020'],
 'Caldor':['CA_UpperSouthAmerican_Eldorado_2019'],'LNU Lightning Cmplx':['USGS_LPC_CA_NoCAL_Wildfires_B5b_2018','USGS_LPC_CA_Sonoma_A3_2013_LAS_2017'],
 'Glass':['USGS_LPC_CA_NoCAL_Wildfires_B5b_2018','USGS_LPC_CA_Sonoma_A4_2013_LAS_2017'],'North Complex':['USGS_LPC_CA_NoCAL_Wildfires_PlumasNF_B2_2018'],
 'Mountain':['USGS_LPC_CA_SoCal_Wildfires_B3_2018_LAS_2019'],'Park':['CA_SierraNevada_1_2022','CA_CarrHirzDeltaFires_2_2019','USGS_LPC_CA_NoCAL_Wildfires_B2_2018'],
 'Kincade':['USGS_LPC_CA_Sonoma_A2_2013_LAS_2017'],'SCU Lightning Cmplx':['CA_SantaClaraCounty_2020'],'Oak':['CA_SierraNevada_11_B22'],'Fawn':['CA_CarrHirzDeltaFires_2_2019'],
 'BEU Lightning Cmplx':['CA_FEMA_Z4_B1_2018'],'River':['USGS_LPC_CA_NoCAL_Wildfires_B1_2018'],'Borel':['CA_SierraNevada_10_2022'],'Beckwourth':['USGS_LPC_CA_NoCAL_Wildfires_PlumasNF_B2_2018'],
 'Zogg':['CA_CarrHirzDeltaFires_1_2019'],'Airport':['USGS_LPC_CA_SoCal_Wildfires_B1_2018_LAS_2019'],
 'Marshall':['CO_DRCOG_1_2020','CO_DRCOG_2_2020']}
def homes(all_fires=False):
    """One row per residence. y=1 destroyed, 0 otherwise. Inaccessible records dropped."""
    d=pd.read_parquet('data/dins.parquet'); r=d[d.STRUCTURECATEGORY.isin(['Single Residence','Multiple Residence','Mixed Commercial/Residential'])&~d.DAMAGE.str.contains('Inaccessible',na=True)].copy()
    r['t']=pd.to_datetime(r.INCIDENTSTARTDATE,unit='ms',errors='coerce'); r['yr']=r.t.dt.year; top=r.groupby(['INCIDENTNAME','yr']).size().reset_index(name='k').sort_values('k').drop_duplicates('INCIDENTNAME',keep='last'); r=r.merge(top[['INCIDENTNAME','yr']],on=['INCIDENTNAME','yr'])  # names repeat across years: keep the larger incident
    mla,mlo=r.groupby('INCIDENTNAME').lat.transform('median'),r.groupby('INCIDENTNAME').lon.transform('median'); r=r[((r.lat-mla).abs()<1)&((r.lon-mlo).abs()<1)].copy()
    r['fire']=r.INCIDENTNAME; r['y']=r.DAMAGE.str.contains('Destroyed').astype(int)
    r['start']=r.groupby('fire').t.transform('median').dt.normalize(); r['yb']=pd.to_numeric(r.YEARBUILT,errors='coerce').where(lambda s:(s>=1850)&(s<=2026))
    r['mobile']=r.STRUCTURETYPE.str.contains('Mobile|Motor',na=False).astype(int); r['multi']=r.STRUCTURETYPE.str.contains('Multi Story',na=False).astype(int)
    r=r[r.fire!='Marshall']   # California had its own small Marshall fire; this name means Colorado's here
    if not all_fires: r=r[r.fire.isin(SURV)]
    r=r[['OBJECTID','fire','start','y','lon','lat','yb','mobile','multi','APN']].rename(columns={'OBJECTID':'id'}); r['id']=r.id.astype(str)
    import geopandas as gpd
    s=gpd.read_parquet('data/study.parquet').to_crs(4326); m=pd.DataFrame(dict(id=['M%d'%i for i in range(len(s))],fire='Marshall',start=pd.Timestamp('2021-12-30'),y=(s.label==2).astype(int).values,lon=s.geometry.x.values,lat=s.geometry.y.values,yb=np.nan,mobile=0,multi=np.nan,APN=None))
    return pd.concat([r,m],ignore_index=True)
