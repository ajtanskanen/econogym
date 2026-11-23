"""

    unemployment_v12
    

    Gym module implementing the Finnish social security including earnings-related components,
    e.g., the unemployment benefit

    - sisältää täyden tuen lapsille
    - mukana myös puolisot (as first-class citizens)
    - arvonlisävero toteutettu
    - full scale kotitaloudet mukana

    Spouse:
    - has same the group modified by gender
    - has the same age
    - has the same children
    - has independent wage and all other state parameters (a first class operator)

    v6 modifies v5 so that the length of life is known at birth
    v7 adds time until disability, time until marriage/divorce, time until having a child as a state variable
    - this should improve fit
    v8 revised fit
    v9 
    - alimony slightly improved
    - child support fixed
    - refitted reemp probs + career impact
    v10
    - enables estimation of retirement age changes
    v11
    - refitting reemp probs
    - reduced complexity of reemp probs
    - inflation now influences minimum salary
    - recalibrated groups, now better balanced
    v12
    - uusi ACKTR SB3:n kanssa
    - siirtymä GYM:istä GYMNASIUM:iin

    fully random events still include:
    - next salary
    - transition from sick leave to disability
    - transition to studying and outside the labor force

    genders are here fixed: main is a man and spouse is a woman (to be improved later)
    - this enables a smaller state space
    - more flexible groups available

"""

import math
import bisect
import itertools
import gymnasium as gym # type: ignore
from gymnasium import spaces, logger, utils, error # type: ignore
from gymnasium.utils import seeding # type: ignore
import numpy as np # type: ignore
import fin_benefits # type: ignore
from . rates import Rates
from scipy.interpolate import interp1d # type: ignore
from . util import compare_q_print,crosscheck_print,test_var
#from . wages_v1 import Wages_v1
#from . wages_v2 import Wages_v2
from . wages_v3 import Wages_v3
from . state_v12 import Statevector_v12
from typing import Optional, List, Tuple
#from . infostate_v5 import Infostate

# class StayDict(dict):
#     '''
#     Apuluokka, jonka avulla tehdään virheenkorjausta
#     '''
#     def __missing__(self, key):
#         return 'Unknown state '+key


class TrackedAction(int):
    '''
    Toimintokoodi, joka kirjaa, luettiinko sitä.

    Tilasiirtymäfunktiot (map_stays) vertaavat toimintoa vain niissä haaroissa,
    joissa agentin valinta voi vaikuttaa. Jos funktio ei lue toimintoa lainkaan
    (esim. työkyvyttömyys tai kesken oleva opiskelu tai äitiysvapaa), valinta ei
    vaikuttanut askeleeseen ja toimintopää maskataan pois head_maskista.
    Toimintoon uudelleen sijoitettu tavallinen int ei enää kirjaa lukuja.
    '''
    def __new__(cls, value):
        obj = super().__new__(cls, value)
        obj.read = False
        return obj

    def _mark(name):
        base = getattr(int, name)
        def method(self, *args):
            self.read = True
            return base(self, *args)
        return method

    # vertailut, joukkojäsenyys (hash + eq), indeksointi ja totuusarvo ovat päätöksiä;
    # tulostus (repr/format) ei ole
    __eq__ = _mark('__eq__')
    __ne__ = _mark('__ne__')
    __lt__ = _mark('__lt__')
    __le__ = _mark('__le__')
    __gt__ = _mark('__gt__')
    __ge__ = _mark('__ge__')
    __hash__ = _mark('__hash__')
    __index__ = _mark('__index__')
    __int__ = _mark('__int__')
    __float__ = _mark('__float__')
    __bool__ = _mark('__bool__')
    del _mark


class UnemploymentEnv_v12(gym.Env):
    """
    Description:
        The Finnish Unemployment Pension Scheme

    Source:
        This environment corresponds to the environment of the Finnish Social Security

    Observation:
        Type: Box(17)  UPDATE! Sama puolisolle
        Num    Observation                Min           Max
        0    Employment status             0             12
        1    Ryhmä                         0              6
        2    time-in-state                 0              2
        3    Accrued old-age pension       0            inf
        4    Paid old-age pension          0            inf
        5    Salary                        0            inf
        6    Age                          25             69
        7    työssä-olo-Ehto               0          28/12
        8    työuran kesto                 0             50
        9    työstä pois (aika)            0            100 OK?
       10    Irtisanottu                   0              1
       11    Käytetty työttämyyskorvausaika
       12    Palkka-alennus
       13    Aika työttämänä ve-iässä
       14    TOE-ajan palkka (tuleva)
       15    Ansiosid. tt-etuuden perustepalkka
       16    OVE maksussa
       ..
       spouse ..
       ..
       5x    Preferenssikohina, jos halutaan

    Employment states:
        Type: Int
        Num     State
        0   Earnings-related Unemployed * 
        1   Full time work * 
        2   Retired * 
        3   Disabled * 
        4   Extended earnings-related unemployment * 
        5   Mother's leave *
        6   Father's leave *
        7   Support for taking care of children at home *
        8   Retired working part-time * 
        9   Retired working full-time * 
        10  Part-time work * 
        11  Outside of work-force *
        12  Student or in the army *
        13  Earnings-unrelated Unemployment (työmarkkinatuki) * 
        14  Sickness benefit *
        15  Dead

    Actions:
        These really depend on the state (see function step)

        Type: Discrete(4)
        Num    Action
        0    Stay in the current state
        1    Switch to the other state (work -> unemployed; unemployed -> work)
        2    Retire if >=min_retirementage
        3    Some other transition
        4    Ove etc

    Reward:
        Reward is the sum of wage and benefit for every step taken, including the termination step

    Starting State:
        Starting state in unemployed at age 18

    Step:
        Each step corresponds to three months in time (0.25 years)

    Episode Termination:
        Age 70
    """

    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second' : 50
    }

    def __init__(self,**kwargs) -> None:
        '''
        Alkurutiinit
        '''
        super().__init__()

        #self.reward_range = [0,100]

        self.setup_default_params()

        # No render mode set
        self.render_mode = None

        # No render mode set
        self.reward_range = (0,10)
        self.timestep: float = 0.25
        self.max_age: float = 90
        self.min_age: float = 18
        self.year: int=2025

        # sets parameters based on kwargs
        self.set_parameters(**kwargs)

        self.gamma = self.annual_gamma #** self.timestep # discounting, no scaling! muuten RL saa väärän gamman
        self.palkkakerroin = (0.8*1.0 + 0.2*1.0/self.reaalinen_palkkojenkasvu)**self.timestep
        self.elakeindeksi = (0.2*1.0 + 0.8*1.0/self.reaalinen_palkkojenkasvu)**self.timestep
        self.kelaindeksi = (0.5*1.0 + 0.5*1.0/self.reaalinen_palkkojenkasvu)**self.timestep # oletetaan, että KELA-indeksi = PTS: 50-50-indeksi
        self.n_age = self.max_age-self.min_age+1
        self.inv_timestep = int(np.round(1/self.timestep)) # pitäisi olla kokonaisluku
        self.n_time = int(np.round((self.n_age-1)*self.inv_timestep))+1

        # karttumaprosentit
        if self.scale_tyel_accrual:
            acc_scaling=1.0+self.scale_additional_tyel_accrual
        else:
            acc_scaling=1

        # scaling for reward, corresponds to temperature in softmax
        self.temperature = 0.10

        self.acc=0.015*self.timestep*acc_scaling
        self.acc_sv=0.62 # sairauspäiväraja, ei skaalata
        if self.year > 2025:
            self.acc_over_52 = self.acc
        else:
            self.acc_over_52 = 0.017*self.timestep*acc_scaling

        self.acc_family=1.17*self.acc
        self.acc_unemp=0.75*self.acc

        self.log_utility_params()

        #self.n_age = self.max_age-self.min_age+1

        if not self.train: # get stats right
            self.mortstop=False

        if self.train: # get stats right
            self.include_emtr=False

        if not self.randomness:
            self.include_npv_mort=False

        if not self.silent:
            if self.mortstop:
                print('Mortality included, stopped')
            else:
                print('Mortality included, not stopped')

        self.n_empl=16 # state of employment, 0,1,2,3,4

        if self.include_ove:
            self.n_actions=5
            self.n_spouse_actions = self.n_actions
        else:
            self.n_actions=5
            self.n_spouse_actions = self.n_actions

        self.include_savings=False
        if self.include_savings:
            self.n_savings=41 # -5,-4,-3,-2,-1,0,1,2,3,4,5
            self.mid_sav_act=np.floor(self.n_savings/2)

            if self.include_parttimeactions:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_parttime_action,self.n_parttime_action,self.n_savings,self.n_savings])
                self.parttime_actions = self.setup_parttime_actions()
            else:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_savings,self.n_savings])
                self.parttime_actions = self.setup_parttime_actions(debug=True)
        else:
            if self.include_parttimeactions:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions,self.n_parttime_action,self.n_parttime_action])
                self.parttime_actions = self.setup_parttime_actions()
            else:
                self.n_parttime_action=3
                self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions])
                self.parttime_actions = self.setup_parttime_actions(debug=True)

        self.default_pt_action = 1 # siirtymäaskeleen tunnit: kokoaikatyössä 40 h, osa-aikatyössä 16 h
        self.states=Statevector_v12(self.n_empl,self.n_groups_encoding,self.n_parttime_action,self.include_mort,self.get_paid_wage)
        self.set_year(self.year)

        #self.setup_state_encoding()
        self.low,self.high = self.states.set_state_limits()

        #self.action_space = spaces.MultiDiscrete([self.n_actions,self.n_spouse_actions])
        self.observation_space = spaces.Box(self.low, self.high, dtype=np.float32)

        if self.use_sigma_reduction:
            self.update_wage_reduction = self.update_wage_reduction_sigma
        else:
            self.update_wage_reduction = self.update_wage_reduction_baseline

        #self.seed()
        self.viewer = None
        self.state = None

        self.steps_beyond_done = None

        # normitetaan työttämyysjaksot askelvälin monikerroiksi
        scale=21.5*12
        self.apvkesto300=np.round(self.ansiopvraha_kesto300/scale/self.timestep)*self.timestep
        self.apvkesto400=np.round(self.ansiopvraha_kesto400/scale/self.timestep)*self.timestep
        self.apvkesto500=np.round(self.ansiopvraha_kesto500/scale/self.timestep)*self.timestep

        self.init_inforate()

        if not self.silent:
            self.explain()

        if self.plotdebug:
            self.states.unit_test_code_decode()
            self.test_swap(n=10)

    def map_save_action(self,sav_act: int) -> float:
        if sav_act>0:
            s=(sav_act-self.mid_sav_act)/100*2
        else:
            s=(sav_act-self.mid_sav_act)/self.mid_sav_act

        return s

    def update_savings(self,age: float,netto: float,savings: float,sav_action: int,empstate: int):
        raise NotImplementedError('Savings are not fully implemented')
        t = self.map_age(age)
        interest=savings*(self.returns[t]-1.0)
        savings=savings+interest

        if savings<0:
            payback = -0.20*savings # lyhennys vähintään  20 % vuodessa
        else:
            payback = 0

        if sav_action>0:
            save = min(0.9*netto,payback+sav_action*netto)
            netto -= save
            savings += save
            mod_sav_act = sav_action
        elif sav_action<0:
            save=sav_action*netto
            if savings+save>self.max_debt and empstate!=2 and age<self.min_retirementage:
                save += payback
                save = min(save,0.9*netto)
                netto +=-save
                savings+=save
                mod_sav_act=sav_action
            elif savings>0 and empstate==2:
                save = sav_action*savings
                netto += -save
                savings+=save
                mod_sav_act=sav_action
            else:
                save=min(0.9*netto,payback)
                netto-=save
                savings+=save
                mod_sav_act=0
        else:
            save=min(0.9*netto,payback)
            netto-=save
            savings+=save
            mod_sav_act=0

        #print(f'netto {netto} savings {savings} mod_sav_act {mod_sav_act}')

        return netto,savings,mod_sav_act

    def setup_parttime_actions(self,debug: bool = False):
        actions=np.zeros((self.n_empl,3))
        #actions=np.zeros((17,3))
        if debug:
            work_actions=np.array([40/40,40/40,40/40])
            parttimework_actions=np.array([20/40,20/40,20/40])
            actions[1,:] = work_actions
            actions[8,:] = parttimework_actions
            actions[9,:] = work_actions
            actions[10,:] = parttimework_actions
        else:
            out_of_work_actions=np.array([0/40,0/40,0/40])
            actions[0,:] = out_of_work_actions
            actions[1,:] = np.array([32/40,40/40,48/40])
            actions[2,:] = out_of_work_actions
            actions[3,:] = out_of_work_actions
            actions[4,:] = out_of_work_actions
            actions[5,:] = out_of_work_actions
            actions[6,:] = out_of_work_actions
            actions[7,:] = out_of_work_actions
            actions[8,:] = np.array([8/40,16/40,24/40])
            actions[9,:] = np.array([32/40,40/40,48/40])
            actions[10,:] = np.array([8/40,16/40,24/40])
            actions[11,:] = out_of_work_actions
            actions[12,:] = out_of_work_actions # opiskelija # np.array([0/40,8/40,16/40])
            actions[13,:] = out_of_work_actions
            actions[14,:] = out_of_work_actions
            actions[15,:] = out_of_work_actions
            #actions[16,:] = np.array([0/40,8/40,16/40])

        return actions

    def hours_carried_over(self,old_empstate: int,empstate: int) -> bool:
        '''
        Luetaanko tuntivalinta (pt-indeksi) tällä askeleella.

        Sama indeksi tarkoittaa eri tiloissa eri tunteja (esim. 2: osa-aikatyössä 24 h, kokoaikatyössä 48 h).
        Jos indeksi periytyisi siirtymään, siirtymän kannattavuus riippuisi edellisen tilan tuntivalinnasta,
        ja kahden toimintopään pitäisi muuttua yhtä aikaa. Siksi tuntivalinta luetaan vain, kun henkilö
        on työssä tilassa, jonka tuntitaulukko on sama kuin edellisellä askeleella. Muuten käytetään
        oletustunteja (default_pt_action), ja tunnit valitaan seuraavasta askeleesta alkaen.
        '''
        return empstate in {1,8,9,10} and np.array_equal(self.parttime_actions[old_empstate],self.parttime_actions[empstate])


    def setup_default_params(self):
        # käytetäänkä exp/log-muunnosta tiloissa vai ei?
        self.dis_ratio=0
        self.nnn=0

        # male low income, male mid, male high, female low, female mid, female high income
        self.n_groups=6
        self.n_groups_encoding=3 # 3+3 = 6
        self.deterministic=True

        #self.osaaikatyonteko=0.65 # = 6kk
        self.ansiopvraha_toe: float=0.5 # = 6kk
        self.karenssi_kesto: float=0.25 #0.25 # = 3kk
        # perheistä 87 % prosenttia on käyttänyt hoitovapaata
        self.mies_jatkaa_kotihoidontuelle: float=0.05 # 5 % koko isyysvapaan käyttäneistä menee myös kotihoidontuelle
        self.nainen_jatkaa_kotihoidontuelle: float=0.30 # 20 % koko äitiysvapaan käyttäneistä menee myös kotihoidontuelle
        self.aitiysvapaa_pois: float=0.02 # per 3 kk
        self.tyohistoria_tyottputki: float=10.0 # vuotta. vähimmäistyöura putkeenpääsylle (oikeasti 5 v ed. 20 v aikana; tässä työura 35 v, josta 10 v)
        self.kht_kesto: float=2.0 # kotihoidontuen kesto 2 v, ei tsekata tarkkaan. (vain se että on alle 3v lapsi)
        self.tyohistoria_vaatimus: float=3.0 # 3 vuotta
        self.tyohistoria_vaatimus500: float=10.0 # p.o. 5 vuotta 20v aikana; 10v tarkoittaa, että 18-38 välin ollut töissä + 5v/20v
        self.ansiopvraha_kesto400: float=400 # päivää
        self.ansiopvraha_kesto300: float=300 # päivää
        self.ansiopvraha_kesto500: float=500 # päivää
        self.minage_500: float=58 # minimi-ikä 500 päivälle
        self.min_salary:float=1100*12 
        self.retage70:bool = False # nostetaanko eläkeikä nopeasti 70:een
        self.eak70:bool = True # korjataanko eak kun ve muuttuu, jos reatage70
        self.tulevaaika70:bool = True # mihin asti tuleva aika lasketaan? 65 vai 70? vain jos reatage70

        self.update_disab_wage_reduction=False # True # päivitä wage reduction, vaikka henkilö on työkyvyttömyyseläkkeellä

        self.map_stays={0: self.stay_unemployed,  1: self.stay_fulltime,         2: self.stay_retired,       3: self.stay_disabled,
                        4: self.stay_pipeline,    5: self.stay_motherleave,      6: self.stay_fatherleave,   7: self.stay_kht,
                        8: self.stay_oa_parttime, 9: self.stay_oa_fulltime,     10: self.stay_parttime,     11: self.stay_outsider,
                       12: self.stay_student,    13: self.stay_tyomarkkinatuki, 14: self.stay_svpaivaraha}


        self.timestep=0.25
        self.max_age=90
        self.min_age=18
        self.min_retirementage=63.5 #65
        self.max_retirementage=68 # 70
        self.max_unemploymentbenefitage=65
        self.max_svbenefitage=65

        self.syntymavuosi=1980
        #self.elinaikakerroin=0.925 # etk:n arvio 1962 syntyneille
        self.elinaikakerroin=0.96344 # vuoden 2017 kuolleisuutta käytettäessä myös elinaikakerroin on sieltä
        #self.elinaikakerroin = self.laske_elinaikakerroin(self.syntymavuosi)

        self.reaalinen_palkkojenkasvu=1.016

        # exploration does not really work here due to the use of history
        #self.reset_exploration_go=False
        #self.reset_exploration_ratio=0.4

        self.train:bool=False
        self.include_parttimeactions:bool=True
        self.include_spouses:bool=True # Puolisot mukana?
        self.include_mort:bool=True # onko kuolleisuus mukana laskelmissa
        self.include_npv_mort:bool=False # onko kuolleisuus eläkeaikana mukana laskelmissa
        #self.include_preferencenoise:bool=True # onko työllisyyspreferenssissä hajonta mukana
        self.perustulo:bool=False # onko Kelan perustulo laskelmissa
        self.universalcredit:bool=False # Yleistuki
        self.randomness:bool=True # onko stokastiikka mukana
        self.mortstop:bool=False # pysäytä kuolleisuuden jälkeen
        self.include_putki:bool=True # työttämyysputki mukana
        self.include_pinkslip:bool=True # irtisanomiset mukana
        self.use_sigma_reduction:bool=True # kumpi palkkareduktio
        self.include_kansanelake:bool=True
        self.include_takuuelake:bool=True
        self.preferencenoise_men_ini_std:float=0.3
        self.preferencenoise_men_std:float=0.09 # per Q
        self.preferencenoise_men_rho:float=0.95
        self.preferencenoise_women_ini_std:float=0.2
        self.preferencenoise_women_std:float=0.06 # per Q
        self.preferencenoise_women_rho:float=0.95
        self.silent:bool=False
        self.include_emtr:bool=False
        # pariskunnan kulutuksen ekvivalenssiasteikko: kummankin puolison kulutus = N/couple_equivalence_scale
        # (OECD muunneltu: 1.5; 2.0 = ei mittakaavaetuja)
        self.couple_equivalence_scale: float=1.5

        self.additional_income_tax=0
        self.additional_income_tax_high=0
        self.additional_tyel_premium=0
        self.additional_kunnallisvero=0
        self.scale_tyel_accrual:bool=False
        self.scale_additional_tyel_accrual:float=0.0
        self.scale_additional_unemp_benefit:float=0.0
        self.include_halftoe:bool=True
        self.porrasta_toe:bool=False
        self.porrastus500:bool=False
        self.include_ove:bool=True
        self.mortplot:bool=False
        self.suojasaanto_toe58:bool=True # suojasääntö: toe-palkka ei alene 58v jälkeen

        self.unemp_limit_reemp:bool=True # työttämästä työlliseksi tn, jos hakee täitä

        # etuuksien laskentavuosi
        self.year=2018

        self.annual_gamma = 0.92 ** self.timestep

        # OVE-parametrit
        self.ove_ratio:float=0.5
        self.min_ove_age:float=61

        self.custom_ben=None # parametrized benefits module

        self.plotdebug=False # tulostetaanko rivi riviltä tiloja
        self.plottkdebug=False

    def set_annual_params(self,year: int) -> None:
        inflation_raw = self.rates.get_inflation()
        self.inflation = np.cumprod(inflation_raw)
        self.inflationfactor = self.inflation[year-2018]

        salaryinflation_raw = self.rates.get_wageinflation()
        self.salaryinflation=np.cumprod(salaryinflation_raw)
        self.salaryinflationfactor = self.salaryinflation[year-2018]
        if year<2023:
            self.isyysvapaa_kesto=0.25 # = 3kk
            self.aitiysvapaa_kesto=0.75 # = 9kk ml vanhempainvapaa
        else:
            self.isyysvapaa_kesto=0.25 # = 3kk
            self.aitiysvapaa_kesto=0.75 # = 9kk ml vanhempainvapaa

        if year>2024:
            self.suojasaanto_toe58 = False

        self.min_salary = 1000 * 12 * self.salaryinflationfactor

        if self.porrasta_toe:
            self.max_toe = 35/12
            if self.year < 2024:
                self.min_toewage=844*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
                self.min_halftoewage=422*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
            else:
                self.min_toewage=930*12*self.salaryinflationfactor/self.salaryinflation[2024-2018]/2 # vuoden 2024 luku 
                self.min_halftoewage=0.5*930*12*self.salaryinflationfactor/self.salaryinflation[2024-2018]/2 # vuoden 2024 luku 
        else:
            self.max_toe=28/12
            if self.year < 2024:
                self.min_toewage=1211*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
                self.min_halftoewage=800*12*self.salaryinflationfactor/self.salaryinflation[2019-2018]/2 # vuoden 2019 luku tilanteessa, jossa ei tessiä
            else:
                self.min_toewage=930*12*self.salaryinflationfactor/self.salaryinflation[2024-2018]/2 # vuoden 2024 luku 
                self.min_halftoewage=0.5*930*12*self.salaryinflationfactor/self.salaryinflation[2024-2018]/2 # vuoden 2024 luku 

        self.setup_unempdays_left(porrastus = self.porrasta_toe)

        self.accbasis_kht=719.0*12*self.salaryinflationfactor 
        self.accbasis_tmtuki=0 # 1413.75*12
        self.disabbasis_tmtuki=1413.75*12*self.salaryinflationfactor 
        self.min_disab_tulevaaika=17_000*self.salaryinflationfactor # vähimmäismäärä 10v ansioita että tuleva aika

        kerroin = self.inflation[year-2018]/self.inflation[2021-2018]
        self.opiskelija_asumismenot_toimeentulo=150*kerroin
        self.opiskelija_asumismenot_asumistuki=150*kerroin
        self.elakelainen_asumismenot_toimeentulo=200*kerroin
        self.elakelainen_asumismenot_asumistuki=200*kerroin
        self.muu_asumismenot_toimeentulo=290*kerroin
        self.muu_asumismenot_asumistuki=290*kerroin
        self.muu_asumismenot_lisa=120*kerroin

        #putkiika=np.array([61,61,61,61,62,63,64,100,100,100,100])
        putkiika=np.array([61,61,61,61,61,62,62,62,63,63,64,99])

        self.initial_benefits_p() # setup initial p for benefits module

        if not self.retage70:
            self.min_tyottputki_ika=putkiika[year-2018] # vuotta. Ikä, jonka täytyttyä pääsee putkeen

    def set_retirementage(self,year: int) -> None:
        if year==2018:
            self.min_retirementage_putki=62.0
            self.min_retirementage=63.25
            self.max_retirementage=68
            self.min_ove_age=61
        elif year==2019:
            self.min_retirementage_putki=62.0
            self.min_retirementage=63.5
            self.max_retirementage=68
            self.min_ove_age=61
        elif year==2020:
            self.min_retirementage_putki=64.0
            self.min_retirementage=63.5
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2021:
            self.min_retirementage_putki=64.0
            self.min_retirementage=63.75
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2022:
            self.min_retirementage_putki=64.0
            self.min_retirementage=64.0
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2023:
            self.min_retirementage_putki=64.0
            self.min_retirementage=64.25
            self.max_retirementage=69
            self.min_ove_age=61
        elif year==2024:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.5
            self.max_retirementage=70
            self.min_ove_age=61
        elif year==2025:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.5
            self.max_retirementage=70
            self.min_ove_age=62
        elif year==2026:
            self.min_retirementage_putki=65.0
            self.min_retirementage=64.75
            self.max_retirementage=70
            self.min_ove_age=62
        elif year==2027:
            self.min_retirementage_putki=65.0
            self.min_retirementage=65
            self.max_retirementage=70
            self.min_ove_age=62
        else:
            raise NotImplementedError('retirement_age')

        if self.retage70:
            #self.elinaikakerroin = self.laske_elinaikakerroin70()*0.96344
            self.min_retirementage_putki = 70
            self.min_retirementage = 70
            self.max_retirementage = 71
            self.max_svbenefitage = self.min_retirementage
            self.max_unemploymentbenefitage = self.min_retirementage
            self.min_tyottputki_ika = 70 # poistetaan suoraan
            self.min_ove_age = 67

    def set_year(self,year: int) -> None:
        '''
        Set up year parameters
        
        :param self: class
        :param year: which year we anlalyze
        '''
        self.year=year

        self.set_retirementage(year)

        self.rates=Rates(year = self.year,silent = self.silent,max_age = self.max_age,max_retage=self.max_retirementage,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,n_empl = self.n_empl)
        self.set_annual_params(year)

        self.ben.set_year(year)
        self.marg=fin_benefits.Marginals(self.ben,year = self.year)

        self.group_weights = self.rates.get_group_weights()
        self.wages_spouse = Wages_v3(year = self.year,silent = self.silent,max_age = self.max_age,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,
            min_retirementage = self.min_retirementage,min_salary = self.min_salary, weights = self.group_weights)
        self.wages_main = Wages_v3(year = self.year,silent = self.silent,max_age = self.max_age,
            n_groups = self.n_groups,timestep = self.timestep,inv_timestep = self.inv_timestep,
            min_retirementage = self.min_retirementage,min_salary = self.min_salary, weights = self.group_weights)

        self.get_wage = self.wages_main.get_wage
        self.get_spousewage = self.wages_spouse.get_wage

        # reemployment probability
        prob_ft_3m,prob_pt_3m,_,parttime_fullemp_prob_3m,fulltime_pt_prob_3m = self.rates.get_reemp_prob_v12()

        self.unemp_reemp_ft_prob = prob_ft_3m # kolmessa kuukaudessa
        self.student_reemp_ft_prob = prob_ft_3m
        self.unemp_reemp_pt_prob = prob_pt_3m # kolmessa kuukaudessa
        self.student_reemp_pt_prob = prob_pt_3m # kolmessa kuukaudessa

        # moving from parttime work to fulltime work
        self.parttime_fullemp_prob = parttime_fullemp_prob_3m # kolmessa kuukaudessa
        self.fulltime_pt_prob = fulltime_pt_prob_3m # kolmessa kuukaudessa, onnistuu aina koodissa

        if self.year>=2025:
            self.ansiopvraha_toe = 1.0
        else:
            self.ansiopvraha_toe = 0.5

        if self.year==2018:
            self.elinaikakerroin=0.96102
        elif self.year==2019:
            self.elinaikakerroin=0.95722
        elif self.year==2020:
            self.elinaikakerroin=0.95404
        elif self.year==2021:
            self.elinaikakerroin=0.94984
        elif self.year==2022:
            self.elinaikakerroin=0.94659
        elif self.year==2023:
            self.elinaikakerroin=0.94419
        elif self.year==2024:
            self.elinaikakerroin=0.94692
        elif self.year==2025:
            self.elinaikakerroin=0.94392 # tämä on paljon suurempi, jos eläkeikä > oletus
        elif self.year==2026:
            self.elinaikakerroin=0.94092
        elif self.year==2027:
            self.elinaikakerroin=0.93792
        else:
            print('unknown year',self.year)

        if self.retage70 and self.eak70:
            self.elinaikakerroin = self.laske_elinaikakerroin70()*self.elinaikakerroin

        self.disability_intensity,self.svpaivaraha_disabilityrate,self.svpaivaraha_short3m = self.rates.get_eff_disab_rate_v11()
        self.pinkslip_intensity = self.rates.get_pinkslip_rate_v12(self.max_retirementage)*self.timestep # skaalataan vuosi timestep:eiksi
        self.birth_intensity = self.rates.get_birth_rate_v11(symmetric=False)
        self.mort_intensity = self.rates.get_mort_rate_v12(self.year) #get_mort_rate()
        self.student_inrate,self.student_outrate = self.rates.get_student_rate_v12() # myös armeijassa olevat tässä
        self.outsider_inrate,self.outsider_outrate = self.rates.get_outsider_rate_v12(self.max_retirementage,R70=self.retage70)
        self.divorce_rate = self.rates.get_divorce_rate()
        self.marriage_rate, self.marriage_matrix, self.marriage_probs = self.rates.get_marriage_rate_v12()

        self.npv_pension,self.npv_gpension = self.comp_npv()
        self.initial_weights = self.rates.get_initial_weights_v12()

        self.states.update_state_encoding(self.min_age,self.max_age,self.min_retirementage,self.min_ove_age,self.timestep)
        self.log_utility_params()

    def comp_npv(self):
        '''
        lasketaan montako timestep:iä (diskontattuna) max_age:n jälkeen henkilä on vanhuuseläkkeellä
        hyvin yksinkertainen toteutus. Tulos on odotettu lukumäärä timestep:jä

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        maxk=int(100/self.timestep)
        npv_pension=np.zeros(maxk+1)
        npv_gpension=np.zeros(maxk+1)

        cpsum_pension  =0.0
        cpsum_gpension = 0.0
        for k in range(0,maxk):
            cpsum_pension = 1 + self.elakeindeksi*cpsum_pension
            cpsum_gpension = 1 + self.gamma*self.elakeindeksi*cpsum_gpension
            npv_pension[k+1] = cpsum_pension
            npv_gpension[k+1] = cpsum_gpension

        if self.plotdebug:
            print('npv_pension:',npv_pension)

        return npv_pension,npv_gpension

    def comp_time_until_v2(self,age: float,intensity,max_age: float=50,initial: bool=False,min_time: float=0.0) -> float:

        '''
        simuloidaan jokaiselle erikseen kauanko aikaa eventiin on. hyvin yksinkertainen toteutus. Tulos on vuosina.
        min_age:n jälkeen henkilöllä on.

        tässä oletetaan, että eventti voi sattua vain kerran. lasketaan aika siihen.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        docont = True
        sattuma = self.np_random.random()
        x = age #+ self.timestep
        b = intensity[int(np.floor(x))]
        if sattuma > b:
            while docont and x < max_age:
                if sattuma <= b:
                    docont = False
                    break

                x += self.timestep
                b += (1-b)*intensity[int(np.floor(x))]

            if docont:
                x = 100

        if initial:
            ret = x-age
        else:
            ret = max(min_time,x-age)

        return ret

    def comp_life_left(self,g: int,age: float) -> float:
        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.
        '''

        ret = self.comp_time_until_v2(age,self.mort_intensity[:,g],max_age=120,initial=False,min_time=0.0)
        if self.plotdebug:
            print(f'For age {age} group {g} comp_life_left x: {ret}')
        return ret

    def comp_until_disab(self,g: int,age: float,state: int=1) -> float:

        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        if state != 3:
            time = self.comp_time_until_v2(age,self.disability_intensity[:,g,state],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            time = 100

        if self.plotdebug and True:
            print(f'For age {age} group {g} comp_until_disab x: {time}')

        return time

    def comp_until_birth(self,g: int,age: float,children: int,initial: bool=False) -> float:

        '''
        simuloidaan npv jokaiselle erikseen kauanko elinaikaa min_age:n jälkeen henkilöllä on.
        hyvin yksinkertainen toteutus. Tulos on vuosina.

        npv <- diskontattu
        npv0 <- ei ole diskontattu
        '''
        kerroin = np.array([1.0,4.0,1.5,2.0,2.0,2.0,2.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0])/1.2 # max 15 children
        ret = self.comp_time_until_v2(age,kerroin[min(15,children)] * self.birth_intensity[:,g],max_age=50,initial=initial,min_time=1.0)
        if self.plotdebug and True:
            print(f'For age {age} and group {g} comp_until_birth x: {ret}')

        return ret

    def laske_elinaikakerroin(self,age: int) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        l62 = 1.0
        lx = 1.0
        sum = 0
        for age in range(62,101):
            lxp1 = (1-kuolleisuus_2024[age]/1000)*lx
            Lx = (lx+lxp1)/2
            d = 1.02**(-(age-62+0.5)) * Lx / l62
            lx = lxp1
            sum += d

        EAL2009 = 16.778288
        EAK = EAL2009 / sum

        return EAK

    def laske_EAL(self,comp_age: int) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        l65 = 1.0
        lx = 1.0
        sum = 0
        for age in range(comp_age,101):
            lxp1 = (1-kuolleisuus_2024[age]/1000)*lx
            Lx = (lx+lxp1)/2
            d = 1.02**(-(age-comp_age+0.5)) * Lx / l65
            lx = lxp1
            sum += d

        return sum

    def laske_elinaikakerroin70(self) -> float:
        # keskiarvoistettu kuolemanvaaraluku 2 desimaalilla 2024
        kuolleisuus_2024 = np.array([1.96,0.19,0.13,0.12,0.06,0.06,0.07,0.05,0.04,0.06,0.06,0.07,0.07,0.09,0.15,0.16,0.25,0.36,0.53,0.51,0.51,0.61,0.66,0.53,0.57,0.56,0.62,0.56,0.56,0.59,0.64,0.64,0.70,0.59,0.71,0.80,0.84,0.87,0.87,0.94,1.04,1.13,1.23,1.27,1.43,1.47,1.64,1.86,2.15,2.30,2.47,2.65,2.99,3.10,3.51,3.87,4.19,4.60,5.03,5.83,6.16,6.75,7.61,7.95,9.26,9.95,10.76,11.37,13.10,13.90,15.30,16.55,18.54,20.18,22.26,24.53,27.05,29.42,33.24,37.13,42.64,47.89,55.69,60.69,68.76,79.13,89.77,102.70,113.42,127.23,146.92,167.31,186.54,206.10,229.40,251.65,281.40,301.55,335.72,330.13,1000])
        EAK = self.laske_EAL(65) / self.laske_EAL(70)

        return EAK

    def test_birth(self,reps: int=1000,scale=1.0):
        npv0=np.zeros(self.n_groups)

        orig = self.birth_intensity.copy()
        self.birth_intensity = orig * scale

        startage = self.min_age
        min_age = 18
        max_age = 50
        syntyneita_basic = np.zeros(self.n_groups)
        for g in range(self.n_groups):
            num = int(np.ceil(max_age-min_age+2)/self.timestep)
            sattuma = self.np_random.uniform(0,1,size=(reps,num))
            for r in range(reps):
                i = 0
                for x in np.arange(min_age,max_age,self.timestep):
                    i = i+1
                    if sattuma[r,i] <= self.birth_intensity[int(np.floor(x)),g]:
                        syntyneita_basic[g] += 1

        syntyneita_v2 = np.zeros(self.n_groups)
        for g in range(self.n_groups):
            for r in range(reps):
                time_to = self.comp_until_birth(g,startage,0,initial=False)
                age = startage
                while age + time_to < max_age:
                    syntyneita_v2[g] += 1
                    age = age + time_to
                    time_to = self.comp_until_birth(g,age,0,initial=False)

        self.birth_intensity = orig.copy()

        if self.plotdebug:
            print('syntyneita_basic',syntyneita_basic,syntyneita_basic/reps)
            print('syntyneita_v2',syntyneita_v2,syntyneita_v2/reps)
            print('ratio syntyneita_v2/syntyneita_basic',syntyneita_v2/syntyneita_basic)


    def comp_time_to_marriage(self, puoliso: int,age: float,g: int, p_g: int) -> Tuple[float,float]:
        '''
        Päivitä puolison/potentiaalisen puolison tila
        Päivitä avioliitto/avoliitto
        '''
        if puoliso>0:
            x_d = self.comp_time_until_v2(age,self.divorce_rate[:],max_age=100,initial=False,min_time=0.0)
            if self.plotdebug and True:
                print(f'For age {age} and group {g} time_to_divorce x: {x_d}')
            x_m = 100
        else:
            x_m = self.comp_time_until_v2(age,self.marriage_matrix[:,g,p_g-3],max_age=100,initial=False,min_time=0.0)
            if self.plotdebug and True:
                print(f'For age {age} and group {g} time_to_marriage d_m: {x_m}')
            x_d = 100

        return x_m,x_d

    def comp_time_to_study(self,state: int,age: float,group: int) -> float:
        '''
        Päivitä puolison/potentiaalisen puolison tila
        Päivitä avioliitto/avoliitto
        '''

        if state == 12: # opiskelija
            x_m = self.comp_time_until_v2(age,self.student_outrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            x_m = self.comp_time_until_v2(age,self.student_inrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)

        if self.plotdebug and True:
            print(f'For age {age} time_to_student x_m: {x_m}')

        return x_m

    def comp_time_to_outsider(self,state: int,age: float,group: int,puoliso: bool) -> float:
        '''
        Päivitä aika outsideriksi/pois outsideristä
        '''

        if group<3:
            if puoliso:
                scale = 0.5
            else:
                scale = 1.5
        else:
            scale = 1.0

        if state == 11: # outsider
            x_m = self.comp_time_until_v2(age,self.outsider_outrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)
        else:
            x_m = self.comp_time_until_v2(age,scale * self.outsider_inrate[:,group],max_age=self.max_age,initial=False,min_time=0.0)

        if self.plotdebug and True:
            print(f'For age {age} time_to_outsider x_m: {x_m}')

        return x_m

    def setup_children(self,p : dict,puoliso: int,employment_state: int,spouse_empstate: int,
                    children_under3: int,children_under7: int,children_under18: int,lapsikorotus_lapsia: int) -> None:
        # tässä ei alku+, koska lapset yhteisiä
        if puoliso>0:
            p['lapsia'] = children_under18
            p['lapsia_paivahoidossa'] = children_under7
            p['lapsia_alle_kouluikaisia'] = children_under7
            p['lapsia_alle_3v'] = children_under3
            p['lapsia_kotihoidontuella'] = 0
            p['lapsikorotus_lapsia'] = lapsikorotus_lapsia

            if employment_state==5 or spouse_empstate==5: # äitiysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state==6 or spouse_empstate==6: # isyysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state in set([0,4,13]) or spouse_empstate in set([0,4,13]):
                p['lapsia_paivahoidossa'] = 0 # oletus on että hoitaa itse
            elif employment_state==7 or spouse_empstate==7: # hoitovapaa
                p['lapsia_paivahoidossa'] = 0
                p['lapsia_kotihoidontuella'] = children_under7

            if employment_state==10 or spouse_empstate==10:
                p['osaaikainen_paivahoito'] = 1 # 1 # lisää tähän tsekki että osa-aikatila on 0 tai 1 mutta ei 2
            else:
                p['osaaikainen_paivahoito'] = 0

            p['saa_elatustukea'] = 0
        else:
            p['lapsia'] = children_under18
            p['lapsia_paivahoidossa'] = children_under7
            p['lapsia_alle_kouluikaisia'] = children_under7
            p['lapsia_alle_3v'] = children_under3
            p['lapsia_kotihoidontuella'] = 0
            p['lapsikorotus_lapsia'] = lapsikorotus_lapsia

            if employment_state==5: # äitiysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state==6: # isyysvapaa
                p['lapsia_paivahoidossa'] = 0
            elif employment_state in set([0,4,13]):
                p['lapsia_paivahoidossa'] = 0 # oletus on että hoitaa itse
            elif employment_state==7: # hoitovapaa
                p['lapsia_paivahoidossa'] = 0
                p['lapsia_kotihoidontuella'] = children_under7

            if employment_state==10:
                p['osaaikainen_paivahoito'] = 1
            else:
                p['osaaikainen_paivahoito'] = 0

            if children_under18>0:
                p['saa_elatustukea'] = 1 # vain yksinhuoltaja
            else:
                p['saa_elatustukea'] = 0

    def initial_benefits_p(self):
        p={}

        p['veromalli'] = 0
        p['kuntaryhma'] = 3
        p['lapsia_kotihoidontuella'] = 0

        if self.year>=2024:
            p['tyottomyysturva_suojaosa_taso']=0
            p['ansiopvrahan_suojaosa']=0
            p['ansiopvraha_lapsikorotus']=0
        elif self.year==2020:
            p['ansiopvrahan_suojaosa'] = 1
            p['ansiopvraha_lapsikorotus'] = 1
            p['tyottomyysturva_suojaosa_taso'] = 500
        else:
            p['ansiopvrahan_suojaosa'] = 1
            p['ansiopvraha_lapsikorotus'] = 1
            p['tyottomyysturva_suojaosa_taso'] = 300

        self.initial_p = p

    def setup_benefits(self,wage: float,benefitbasis: float,kansanelake: float,tyoelake: float,employment_state: int,pt_state: int,
                    time_in_state: float,age: float,used_unemp_benefit: float,children_under3: int,children_under7: int,children_under18: int,puoliso: int=0,
                    irtisanottu: int= 0,karenssia_jaljella: float= 0,p2: Optional[dict] = None,alku='omat_',puolisoalku='puoliso_') -> dict:
        if p2 is not None:
            p = p2.copy()
        else:
            p = self.initial_p.copy()

        p[alku+'perustulo'] = 0 # ei perustuloa tässä mallissa
        p[alku+'saa_elatustukea'] = 0
        p[alku+'opiskelija'] = 0
        p[alku+'elakkeella'] = 0
        p[alku+'toimeentulotuki_vahennys'] = 0
        p[alku+'ika'] = age
        p[alku+'tyoton'] = 0
        p[alku+'peruspaivarahalla'] = 0
        p[alku+'saa_ansiopaivarahaa'] = 0
        p[alku+'vakiintunutpalkka'] = 0

        p[alku+'tyottomyyden_kesto'] = 0
        p[alku+'isyysvapaalla'] = 0
        p[alku+'aitiysvapaalla'] = 0
        p[alku+'kotihoidontuella'] = 0
        p[alku+'tyoelake'] = 0
        p[alku+'tyokyvyttomyyselake'] = 0
        p[alku+'osittainenvanhuuselake'] = 0
        p[alku+'vanhuuselake'] = 0
        p[alku+'kansanelake'] = 0
        p[alku+'elake_maksussa'] = 0
        p[alku+'elakkeella'] = 0
        p[alku+'sairauspaivarahalla'] = 0
        p[alku+'disabled'] = 0
        p[alku+'tyoaika'] = 0

        if employment_state==15:
            p[alku+'alive'] = 0
        else:
            p[alku+'alive'] = 1

        if employment_state==1:
            p[alku+'tyoton'] = 0 # voisi olla työtön siinä mielessä, että oikeutettu soviteltuun päivärahaan
            p[alku+'t'] = wage/12
            p[alku+'vakiintunutpalkka'] = wage/12
            p[alku+'saa_ansiopaivarahaa'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 32
            elif pt_state==1:
                p[alku+'tyoaika'] = 40
            else:
                p[alku+'tyoaika'] = 48
        elif employment_state==0: # työtön, ansiopäivärahalla
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'saa_ansiopaivarahaa'] = 1
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)

                if irtisanottu<1 and karenssia_jaljella>0:
                    #p[alku+'saa_ansiopaivarahaa'] = 0
                    p[alku+'omavastuukerroin'] = max(0,1.0 - karenssia_jaljella/self.timestep)
                    #p[alku+'tyoton'] = 0

                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==13: # työmarkkinatuki
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'peruspaivarahalla'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                if age<25:
                    p[alku+'toimeentulotuki_vahennys'] = 0.2 # kertakieltäytyminen
                else:
                    p[alku+'toimeentulotuki_vahennys'] = 0

                # karenssi??
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==3: # tk
            p[alku+'t'] = 0
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12 # tk
            if age<self.min_retirementage:
                p[alku+'tyokyvyttomyyselake'] = tyoelake/12 
            else:
                p[alku+'vanhuuselake'] = tyoelake/12 
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'disabled'] = 1
        elif employment_state==4: # työttömyysputki
            if age<self.max_unemploymentbenefitage:
                p[alku+'tyoton'] = 1
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'saa_ansiopaivarahaa'] = 1
                p[alku+'tyottomyyden_kesto'] = 12*21.5*(used_unemp_benefit-self.timestep)
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'tyoton'] = 0 # ei oikeutta työttömyysturvaan
                p[alku+'t'] = 0
                p[alku+'vakiintunutpalkka'] = 0
                p[alku+'saa_ansiopaivarahaa'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==5: # ansiosidonnainen vanhempainvapaa, äidit
            p[alku+'aitiysvapaalla'] = 1
            p[alku+'aitiysvapaa_kesto'] = time_in_state
            if time_in_state<=0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
            else:
                p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'saa_ansiopaivarahaa'] = 1
        elif employment_state==6: # ansiosidonnainen vanhempainvapaa, isät
            p[alku+'isyysvapaalla'] = 1
            p[alku+'isyysvapaa_kesto'] = time_in_state
            if time_in_state<=0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
            else:
                p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'saa_ansiopaivarahaa'] = 1
        elif employment_state==7: # hoitovapaa
            p[alku+'kotihoidontuella'] = 1
            p[alku+'kotihoidontuki_kesto'] = time_in_state
            p[alku+'t'] = 0
            p[alku+'vakiintunutpalkka'] = benefitbasis/12
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==2: # vanhuuseläke
            if age >= self.min_retirementage-1:
                p[alku+'t'] = 0
                p[alku+'elakkeella'] = 1
                p[alku+'tyoelake'] = tyoelake/12
                p[alku+'kansanelake'] = kansanelake/12
                p[alku+'vanhuuselake'] = tyoelake/12 # ove
            else:
                p[alku+'t'] = 0
                p[alku+'elakkeella'] = 0
                p[alku+'tyoelake'] = 0
                p[alku+'vanhuuselake'] = 0
        elif employment_state==8: # ve+osatyö
            p[alku+'t'] = wage/12
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'vanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 8
            elif pt_state==1:
                p[alku+'tyoaika'] = 16
            else:
                p[alku+'tyoaika'] = 24
        elif employment_state==9: # ve+työ
            p[alku+'t'] = wage/12
            p[alku+'elakkeella'] = 1
            p[alku+'tyoelake'] = tyoelake/12
            p[alku+'kansanelake'] = kansanelake/12
            p[alku+'vanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 32
            elif pt_state==1:
                p[alku+'tyoaika'] = 40
            else:
                p[alku+'tyoaika'] = 48
        elif employment_state==10: # osa-aikatyö
            p[alku+'t'] = wage/12
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
            if pt_state==0:
                p[alku+'tyoaika'] = 8
            elif pt_state==1:
                p[alku+'tyoaika'] = 16
            else:
                p[alku+'tyoaika'] = 24
        elif employment_state==11: # työelämän ulkopuolella
            p[alku+'toimeentulotuki_vahennys'] = 0 # oletetaan että ei kieltäytynyt työstä
            p[alku+'t'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==12: # opiskelija
            p[alku+'opiskelija'] = 1
            p[alku+'t'] = 0
            p[alku+'tyoelake'] = tyoelake/12 # ove
            p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
        elif employment_state==14: # sv-päiväraha
            if time_in_state<0.25:
                p[alku+'t'] = wage/12 # palkkaa maksetaan 3 kk tässä mallissa
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'sairauspaivarahalla'] = 1
            else:
                p[alku+'t'] = 0
                p[alku+'tyoelake'] = tyoelake/12 # ove
                p[alku+'osittainenvanhuuselake'] = tyoelake/12 # ove
                p[alku+'vakiintunutpalkka'] = benefitbasis/12
                p[alku+'sairauspaivarahalla'] = 1
        elif employment_state==15: # kuollut
            p[alku+'t'] = 0
        else:
            print('Unknown employment_state ',employment_state)

        p[alku+'elake_maksussa'] = p[alku+'tyoelake']+p[alku+'kansanelake']

        # if self.year>=2024:
        #     p['ansiopvrahan_suojaosa'] = 1
        #     p['ansiopvraha_lapsikorotus'] = 1
        # else:
        #     p['ansiopvrahan_suojaosa'] = 1
        #     p['ansiopvraha_lapsikorotus'] = 1
        #     p['tyottomyysturva_suojaosa_taso'] = 300

        if puoliso>0 and employment_state!=15:
            p['aikuisia'] = 2
        elif alku != puolisoalku:
            p['aikuisia'] = 1
            p[puolisoalku+'opiskelija'] = 0
            p[puolisoalku+'peruspaivarahalla'] = 0
            p[puolisoalku+'elakkeella'] = 0
            p[puolisoalku+'toimeentulotuki_vahennys'] = 0
            p[puolisoalku+'ika'] = age
            p[puolisoalku+'tyoton'] = 0
            p[puolisoalku+'saa_ansiopaivarahaa'] = 0
            p[puolisoalku+'vakiintunutpalkka'] = 0
            p[puolisoalku+'tyottomyyden_kesto'] = 0
            p[puolisoalku+'isyysvapaalla'] = 0
            p[puolisoalku+'aitiysvapaalla'] = 0
            p[puolisoalku+'kotihoidontuella'] = 0
            p[puolisoalku+'tyoelake'] = 0
            p[puolisoalku+'tyokyvyttomyyselake'] = 0
            p[puolisoalku+'osittainenvanhuuselake'] = 0
            p[puolisoalku+'vanhuuselake'] = 0
            p[puolisoalku+'kansanelake'] = 0
            p[puolisoalku+'elakkeella'] = 0
            p[puolisoalku+'sairauspaivarahalla'] = 0
            p[puolisoalku+'disabled'] = 0
            p[puolisoalku+'t'] = 0

        return p

    def setup_asumismenot(self,employment_state: int,puoliso: int,spouse_empstate: int,children_under18: int,p : dict) -> None:
        puolisokerroin=0.75
        if employment_state==12: # opiskelija
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.opiskelija_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.opiskelija_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in set([2,3,8,9]):
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.opiskelija_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.opiskelija_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa

        elif employment_state in set([2,3,8,9]): # eläkeläinen
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.elakelainen_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.elakelainen_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in set([2,3,8,9]):
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.elakelainen_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.elakelainen_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa
        elif employment_state==15:
            p['asumismenot_toimeentulo'] = 0
            p['asumismenot_asumistuki'] = 0
        else: # muu
            if puoliso>0:
                p['asumismenot_toimeentulo'] = self.muu_asumismenot_toimeentulo*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.muu_asumismenot_asumistuki*puolisokerroin+children_under18*self.muu_asumismenot_lisa
                if spouse_empstate==12:
                    p['asumismenot_toimeentulo'] += self.opiskelija_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.opiskelija_asumismenot_asumistuki*puolisokerroin
                elif spouse_empstate in set([2,3,8,9]):
                    p['asumismenot_toimeentulo'] += self.elakelainen_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.elakelainen_asumismenot_asumistuki*puolisokerroin
                else:
                    p['asumismenot_toimeentulo'] += self.muu_asumismenot_toimeentulo*puolisokerroin
                    p['asumismenot_asumistuki'] += self.muu_asumismenot_asumistuki*puolisokerroin
            else:
                p['asumismenot_toimeentulo'] = self.muu_asumismenot_toimeentulo+children_under18*self.muu_asumismenot_lisa
                p['asumismenot_asumistuki'] = self.muu_asumismenot_asumistuki+children_under18*self.muu_asumismenot_lisa

    def setup_contrafactual(self,empstate: int,wage: float,pot_wage: float,unempwage_basis: float,jasen: int,unempwage: float): #,ptact: int):
        '''
        setup contrafactual state
        returns empstate0, empstate1, empwage0, empwage1, benefitbasis0, benefitbasis1
        '''
        if empstate in set([0,4]):
            return empstate,1,0,pot_wage,max(unempwage,unempwage_basis),0
        elif empstate in set([5,6,7,11,12,13,14]):
            return empstate,1,0,pot_wage,max(unempwage,unempwage_basis),0
        elif empstate in set([1,10]):
            if jasen:
                return 0,empstate,0,wage,max(unempwage,unempwage_basis),0
            else:
                return 13,empstate,0,wage,0,0
        elif empstate in set([3,2]):
            return empstate,empstate,0,0,0,0
        elif empstate in {8,9}:
            return 2,empstate,0,wage,0,0
        else:
            return 15,15,0,0,0,0

    def setup_couples(self,age: float,wage: float,benefitbasis: float,main_kansanelake: float,main_tyoelake: float,
            main_employment_state: int,main_pt_state: int,main_time_in_state: float,main_used_unemp_benefit: float,
            children_under3: int,children_under7: int,children_under18: int,main_irtisanottu: int,karenssia_jaljella: float,
            spouse_wage: float,spouse_benefitbasis: float,spouse_kansanelake: float,puoliso_tyoelake: float,
            spouse_empstate: int,spouse_pt_state: int,spouse_time_in_state: float,puoliso_used_unemp_benefit: float,
            puoliso_irtisanottu: int,puoliso_karenssia_jaljella: float):

        p = self.setup_benefits(wage,benefitbasis,main_kansanelake,main_tyoelake,main_employment_state,main_pt_state,main_time_in_state,age,main_used_unemp_benefit,
            children_under3,children_under7,children_under18,puoliso=1,
            irtisanottu=main_irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')

        p = self.setup_benefits(spouse_wage,spouse_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,age,puoliso_used_unemp_benefit,
                  children_under3,children_under7,children_under18,puoliso=1,
                  irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,
                  alku='puoliso_',p2=p)
        
        p['toimeentulotuki_vahennys'] = max(p['toimeentulotuki_vahennys'],p['puoliso_toimeentulotuki_vahennys'])    

        self.setup_asumismenot(main_employment_state,1,spouse_empstate,children_under18,p)
        self.setup_children(p,1,main_employment_state,spouse_empstate,children_under3,children_under7,children_under18,children_under18)
        p['aikuisia'] = 2

        return p

    def comp_benefits(self,wage: float,benefitbasis: float,main_kansanelake: float,tyoelake: float,employment_state: int,pt_state: int,
                    time_in_state: float,children_under3: int,children_under7: int,children_under18: int,ika: float,
                    puoliso: int,spouse_empstate: int,spouse_pt_state: int,spouse_wage: float,spouse_kansanelake: float,puoliso_tyoelake: float,
                    puoliso_benefitbasis: float,spouse_time_in_state: float,
                    used_unemp_benefit: float, puoliso_used_unemp_benefit: float,
                    g: int,p_g: int,
                    irtisanottu: int = 0,puoliso_irtisanottu: int = 0,karenssia_jaljella: float = 0,
                    puoliso_karenssia_jaljella: float = 0, ove: bool = False,debug: bool = False,
                    potential_wage: float = 0,potential_spouse_wage: float = 0,unempwage_basis: float = 0,
                    puoliso_unempwage_basis: float = 0, kassanjasen: bool =False,unempwage: float = 0,puoliso_unempwage: float = 0):
        '''
        Kutsuu fin_benefits-modulia, jonka avulla lasketaan etuudet ja huomioidaan verotus
        Laske etuuksien arvo, kun
            wage on palkka
            benefitbasis on etuuksien perusteena oleva ansio
            pension on maksettavan eläkkeen määrä
            employment_state on töissä olo (0)/työttämyys (1)/eläkkeellä olo (2) jne.
            time_in_state on kesto tilassa
            ika on henkilän ikä
        '''

        if puoliso>0 and not (employment_state==15 or spouse_empstate==15): # pariskunta
            p = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                    children_under3,children_under7,children_under18,irtisanottu,karenssia_jaljella,
                    spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                    puoliso_irtisanottu,puoliso_karenssia_jaljella)

            netto,benefitq = self.ben.laske_tulot_v3(p,include_takuuelake = self.include_takuuelake,omatalku='',puolisoalku='puoliso_',
                split_costs=True,set_equal=True,add_kansanelake=False) # kansaneläke already included
            benefitq['netto'] = netto
            netto=netto*12

            if self.include_emtr:
                emtr_tilat=set([0,1,4,5,6,7,8,9,10,11,12,13,14])
                if employment_state in emtr_tilat:
                    printtaa=True

                    e0,e1,w0,w1,ow0,ow1 = self.setup_contrafactual(employment_state,wage,potential_wage,unempwage_basis,kassanjasen,unempwage)

                    p0 = self.setup_couples(ika,w0,ow0,main_kansanelake,tyoelake,e0,pt_state,0,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    p1 = self.setup_couples(ika,w1,ow1,main_kansanelake,tyoelake,e1,pt_state,0,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    _,_,tvax = self.marg.comp_emtr(p0,p1,w1,dt=1200)
                    _,effx,_ = self.marg.comp_emtr(p,p,wage,dt=1200)
                    benefitq['omat_emtr'] = effx
                    benefitq['omat_tva'] = tvax
                    if w1<1.0 or w1<w0+1.0:
                        print('co omat',employment_state,w0,w1)
                        self.render(render_puoliso=False,render_omat=True)
                    if tvax<1.0:
                        print('co omat tvax',employment_state,w0,w1,tvax)
                        self.render(render_puoliso=False,render_omat=True)
                else:
                    benefitq['omat_emtr'] = np.nan
                    benefitq['omat_tva'] = np.nan

                if spouse_empstate in emtr_tilat:
                    printtaa=True
                    pe0,pe1,pw0,pw1,pow0,pow1 = self.setup_contrafactual(spouse_empstate,spouse_wage,potential_spouse_wage,puoliso_unempwage_basis,kassanjasen,puoliso_unempwage)
                    if pw1<1.0 or pw1<pw0+1.0:
                        print('co puoliso',spouse_empstate,pw0,pw1,ika,spouse_wage)
                        self.render(render_puoliso=True,render_omat=False)
                    pp0 = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            pw0,pow0,spouse_kansanelake,puoliso_tyoelake,pe0,spouse_pt_state,0,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    pp1 = self.setup_couples(ika,wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,used_unemp_benefit,
                            children_under3,children_under7,children_under18,irtisanottu,0,
                            pw1,pow1,spouse_kansanelake,puoliso_tyoelake,pe1,spouse_pt_state,0,puoliso_used_unemp_benefit,
                            puoliso_irtisanottu,0)
                    nettox2,_,tvax2 = self.marg.comp_emtr(pp0,pp1,pw1,dt=1200,alku='puoliso_')
                    _,effx2,_ = self.marg.comp_emtr(p,p,spouse_wage,dt=1200,alku='puoliso_')
                    if tvax2<1.0:
                        print('puoliso tvax',spouse_empstate,pw0,pw1,tvax2)
                        self.render(render_puoliso=True,render_omat=False)
                    benefitq['puoliso_emtr'] = effx2
                    benefitq['puoliso_tva'] = tvax2
                else:
                    benefitq['puoliso_emtr'] = np.nan
                    benefitq['puoliso_tva'] = np.nan
            else:
                benefitq['omat_emtr'] = np.nan
                benefitq['puoliso_emtr'] = np.nan
                benefitq['omat_tva'] = np.nan
                benefitq['puoliso_tva'] = np.nan

            benefitq['omat_potential_wage'] = potential_wage
            benefitq['puoliso_potential_wage'] = potential_spouse_wage

            if benefitq['omat_netto']<1e-6 or benefitq['puoliso_netto']<1e-6:
                if benefitq['omat_netto']<1e-6:
                    benefitq['omat_netto'] = 1.0
                    if benefitq['puoliso_netto'] > 2.0:
                        benefitq['puoliso_netto'] -= 1.0
                else:
                    benefitq['puoliso_netto'] = 1.0
                    if benefitq['omat_netto'] > 2.0:
                        benefitq['omat_netto'] -= 1.0

            # laske_tulot_v3 (set_equal=True) jakaa kotitalouden nettotulot N puoliksi.
            # Hyödyssä kummankin kulutus on N/couple_equivalence_scale, joten skaalataan N/2 -> N/scale.
            # benefitq jää kirjanpidolliseksi (omat_netto+puoliso_netto = netto).
            couple_factor = 2.0/self.couple_equivalence_scale
            netto_omat = benefitq['omat_netto']*12*couple_factor
            netto_puoliso = benefitq['puoliso_netto']*12*couple_factor
        else: # ei pariskunta
            if employment_state in [5,6,7]: # vanhempainvapaalla
                if spouse_empstate not in [5,6,7] or (spouse_empstate in [5,6,7] and g>p_g):
                    c3=children_under3
                    c7=children_under7
                    c18=children_under18
                    p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                    self.setup_children(p,puoliso,employment_state,-1,c3,c7,c18,children_under18)
                    self.setup_asumismenot(employment_state,0,-1,children_under18,p)
                else: # molemmat ei vanhempainvapaalla yhtä aikaa niin että saavat lapsilisät
                    # lapset 0 tässä, yksinkertaistus
                    p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                        0,0,0,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                    c3,c7,c18=0,0,0
                    self.setup_children(p,puoliso,employment_state,spouse_empstate,c3,c7,c18,children_under18)
                    self.setup_asumismenot(employment_state,0,-1,0,p)
            elif employment_state!=15 and (g>p_g or spouse_empstate==15) and spouse_empstate not in [5,6,7]:
                # lapset itsellä, ei puolisolla. tässä epäsymmetria
                c3=children_under3
                c7=children_under7
                c18=children_under18
                p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                    c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                self.setup_children(p,puoliso,employment_state,-1,children_under3,children_under7,children_under18,children_under18)
                self.setup_asumismenot(employment_state,0,-1,children_under18,p)
            else:
                # lapset 0 tässä, yksinkertaistus
                p = self.setup_benefits(wage,benefitbasis,main_kansanelake,tyoelake,employment_state,pt_state,time_in_state,ika,used_unemp_benefit,
                    0,0,0,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=karenssia_jaljella,alku='')
                c3,c7,c18=0,0,0
                self.setup_children(p,puoliso,employment_state,spouse_empstate,0,0,0,children_under18)
                self.setup_asumismenot(employment_state,0,-1,0,p)

            netto1,benefitq1 = self.ben.laske_tulot_v3(p,include_takuuelake = self.include_takuuelake,split_costs=True,add_kansanelake=False,set_equal=False) # kansaneläke jo mukana

            if spouse_empstate in [5,6,7]:
                if employment_state not in [5,6,7] or (employment_state in [5,6,7] and p_g>g):
                    pc3=children_under3
                    pc7=children_under7
                    pc18=children_under18
                    p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              children_under3,children_under7,children_under18,puoliso=0,irtisanottu=puoliso_irtisanottu,
                              karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                    self.setup_children(p2,puoliso,spouse_empstate,-1,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(spouse_empstate,0,-1,pc18,p2)
                else:
                    p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              0,0,0,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                    self.setup_children(p2,puoliso,spouse_empstate,-1,0,0,0,children_under18)
                    self.setup_asumismenot(spouse_empstate,0,-1,0,p2)
                    pc3,pc7,pc18 = 0,0,0
            elif spouse_empstate!=15 and (g<p_g or employment_state==15) and employment_state not in [5,6,7]:
                # lapsilisat maksetaan puolisolle
                pc3=children_under3
                pc7=children_under7
                pc18=children_under18
                p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                          pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='')
                self.setup_children(p2,puoliso,spouse_empstate,-1,pc3,pc7,pc18,pc18)
                self.setup_asumismenot(spouse_empstate,0,-1,pc18,p2)
                pc3=children_under3
                pc7=children_under7
                pc18=children_under18
            else:
                p2 = self.setup_benefits(spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_empstate,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                          0,0,0,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=puoliso_karenssia_jaljella,alku='') 
                self.setup_children(p2,puoliso,spouse_empstate,-1,0,0,0,children_under18)
                self.setup_asumismenot(spouse_empstate,0,-1,0,p2)
                pc3,pc7,pc18 = 0,0,0

            netto2,benefitq2 = self.ben.laske_tulot_v3(p2,include_takuuelake = self.include_takuuelake,omat='puoliso_',puoliso='omat_',omatalku='',
                                                       puolisoalku='puoliso_',split_costs=True,add_kansanelake=False,set_equal=False,include_commuting=True) # switch order
            netto = netto1+netto2

            if self.include_emtr:
                emtr_tilat=set([0,1,4,5,6,7,10,11,13,14])
                if employment_state in emtr_tilat:
                    printtaa=True
                    e0,e1,w0,w1,ow0,ow1 = self.setup_contrafactual(employment_state,wage,potential_wage,unempwage_basis,kassanjasen,unempwage)

                    p0 = self.setup_benefits(w0,ow0,main_kansanelake,tyoelake,e0,pt_state,0,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(p0,0,e0,employment_state,c3,c7,c18,c18)
                    self.setup_asumismenot(e0,0,employment_state,c18,p0)

                    p1 = self.setup_benefits(w1,ow1,main_kansanelake,tyoelake,e1,pt_state,time_in_state,ika,used_unemp_benefit,
                        c3,c7,c18,puoliso=0,irtisanottu=irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(p1,0,e1,employment_state,c3,c7,c18,c18)
                    self.setup_asumismenot(e1,0,employment_state,c18,p1)
                    if w1<1.0 or w1<w0+1.0:
                        print('omat',employment_state,w0,w1)
                        self.render()

                    nettox,_,tvax = self.marg.comp_emtr(p0,p1,w1,dt=1200)#,display=printtaa)
                    _,effx,_ = self.marg.comp_emtr(p,p,wage,dt=1200)
                    benefitq1['omat_emtr'] = effx
                    benefitq1['omat_tva'] = tvax
                else:
                    benefitq1['omat_emtr'] = np.nan
                    benefitq1['omat_tva'] = np.nan

                if spouse_empstate in emtr_tilat:
                    pe0,pe1,pw0,pw1,pow0,pow1 = self.setup_contrafactual(spouse_empstate,spouse_wage,potential_spouse_wage,puoliso_unempwage_basis,kassanjasen,puoliso_unempwage)
                    pp0 = self.setup_benefits(pw0,pow0,spouse_kansanelake,puoliso_tyoelake,pe0,spouse_pt_state,0,ika,puoliso_used_unemp_benefit,
                              pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(pp0,0,pe0,spouse_empstate,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(pe0,0,spouse_empstate,pc18,pp0)
                    if pw1<1.0 or pw1<pw0+1.0:
                        print('puoliso',spouse_empstate,pw0,pw1)
                        self.render()

                    pp1 = self.setup_benefits(pw1,pow1,spouse_kansanelake,puoliso_tyoelake,pe1,spouse_pt_state,spouse_time_in_state,ika,puoliso_used_unemp_benefit,
                              pc3,pc7,pc18,puoliso=0,irtisanottu=puoliso_irtisanottu,karenssia_jaljella=0,alku='')
                    self.setup_children(pp1,0,pe1,spouse_empstate,pc3,pc7,pc18,pc18)
                    self.setup_asumismenot(pe1,0,spouse_empstate,pc18,pp1)

                    nettox2,_,tvax2 = self.marg.comp_emtr(pp0,pp1,pw1,dt=1200,alku='')
                    _,effx2,_ = self.marg.comp_emtr(p2,p2,spouse_wage,dt=1200,alku='')

                    benefitq2['puoliso_emtr'] = effx2
                    benefitq2['puoliso_tva'] = tvax2
                else:
                    benefitq2['puoliso_emtr'] = np.nan
                    benefitq2['puoliso_tva'] = np.nan
            else:
                benefitq1['omat_emtr'] = np.nan
                benefitq2['puoliso_emtr'] = np.nan
                benefitq1['omat_tva'] = np.nan
                benefitq2['puoliso_tva'] = np.nan

            benefitq1['omat_potential_wage'] = potential_wage
            benefitq2['puoliso_potential_wage'] = potential_spouse_wage

            if netto1<1 and debug:
                print(f'netto<1, omat tila {employment_state}',wage,benefitbasis,main_kansanelake,tyoelake,time_in_state,ika,children_under3,children_under7,children_under18)
            if netto2<1 and puoliso>0 and debug:
                print(f'netto<1, spouse {spouse_empstate}',spouse_wage,puoliso_benefitbasis,spouse_kansanelake,puoliso_tyoelake,spouse_time_in_state,ika)

            if (benefitq1['omat_netto']<1e-6 or benefitq2['puoliso_netto']<1e-6) and debug:
                print(f'omat netto {employment_state}: ',benefitq1['omat_netto'])
                print(f'puoliso netto {spouse_empstate}: ',benefitq2['puoliso_netto'])

            netto_omat=benefitq1['omat_netto']*12
            netto_puoliso=benefitq2['puoliso_netto']*12

            benefitq = self.ben.add_q(benefitq1,benefitq2)
            benefitq['netto'] = netto
            netto=netto*12

        return netto,benefitq,netto_omat,netto_puoliso

    def seed(self, seed: Optional[int] =None):
    #    '''
    #    Open AI interfacen mukainen seed-funktio, joka alustaa satunnaisluvut
    #    '''
        #self.np_random, seed = seeding.np_random(seed)

        self.env_seed(move_seed=seed, init_seed=seed)

        return [seed]

    def env_seed(self, move_seed=None,init_seed=None):
        '''
        Alustetaan envin oma satunnaislukugeneraattori self.np_random.
        Globaaliin numpy- tai Python-satunnaislukutilaan ei kosketa, joten saman prosessin
        envit ja muu koodi eivät vaikuta toistensa satunnaislukuihin.
        Kaikki satunnaisuus tulee yhdestä generaattorista, joten init_seed on
        käytössä vain jos move_seed puuttuu.
        '''
        seed = move_seed if move_seed is not None else init_seed
        if seed is not None:
            self.np_random, _ = seeding.np_random(seed)
            if self.plotdebug:
                print('env seed',seed)

    # Tilat, joissa henkilön toimintopäitä ei maskata koskaan (työttömyys ja työmarkkinatuki):
    # myös tuntipää opetetaan näissä tiloissa, vaikka valinta ei vaikuta askeleeseen.
    head_mask_free_states = frozenset({0,13})

    def make_head_mask(self,main_used: bool,spouse_used: bool,main_hours_used: bool,spouse_hours_used: bool) -> np.ndarray:
        '''
        Toimintopäiden relevanssimaski action_spacen järjestyksessä.
        Pää on relevantti, jos sen valinta vaikutti askeleeseen: henkilön oma valinta
        käytettiin (elossa, ei pakotettua siirtymää) ja tuntivalinta vain työssä
        (tilat 1, 8, 9, 10), joissa parttime_actions vaihtelee, eikä siirtymäaskeleella
        (ks. hours_carried_over).
        '''
        n = len(self.action_space.nvec)
        if n == 6:   # toiminta, puolison toiminta, tunnit, puolison tunnit, säästö, puolison säästö
            mask = [main_used,spouse_used,main_hours_used,spouse_hours_used,main_used,spouse_used]
        elif n == 4 and self.include_savings: # toiminta, puolison toiminta, säästö, puolison säästö
            mask = [main_used,spouse_used,main_used,spouse_used]
        elif n == 4: # toiminta, puolison toiminta, tunnit, puolison tunnit
            mask = [main_used,spouse_used,main_hours_used,spouse_hours_used]
        else:
            mask = [main_used,spouse_used][:n]
        return np.asarray(mask,dtype=np.float32)

    def rng_uniform(self,low: float,high: float) -> float:
        '''
        Tasajakauma välillä [low,high) envin omalla generaattorilla.
        Sama kaava kuin Pythonin uniform-funktiossa, joten toimii myös kun low > high.
        '''
        return low + (high-low)*self.np_random.random()

    def rng_choice(self,values,weights):
        '''
        Arpoo yhden alkion values-taulukosta painoilla weights envin omalla generaattorilla.
        Sama algoritmi kuin Pythonin choices-funktiossa (kumulatiiviset painot + bisect),
        jotta jakauma ei muutu myöskään silloin, kun painoissa on negatiivisia arvoja
        (initial_weights-taulukossa on niitä joillakin ryhmillä).
        '''
        cum_weights = list(itertools.accumulate(float(w) for w in weights))
        r = self.np_random.random()*cum_weights[-1]
        return values[bisect.bisect(cum_weights,r,0,len(values)-1)]

    def scale_pension(self,pension: float,age: float,scale: bool = True,unemp_after_ra: float = 0,elinaikakerroin: bool = True):
        '''
        Elinaikakertoimen ja lykkäyskorotuksen huomiointi
        '''
        if elinaikakerroin:
            eak = self.elinaikakerroin
        else:
            eak = 1

        if scale:
            if self.plotdebug:
                print('scale pension','eak',eak,'pension',pension,'age',age,'unemp_after_ra',unemp_after_ra,'kerroin',eak*pension*self.elakeindeksi*(1+0.048*(age-self.min_retirementage-unemp_after_ra)) )

            return eak*pension*self.elakeindeksi*(1.0+0.048*(age - self.min_retirementage - unemp_after_ra))
        else:
            return eak*pension*self.elakeindeksi


#############################
#
# STATE TRANSITIONS
#
#############################

    def move_to_parttime(self,raw_wage: float,pt_action: int,pension: float,tyoelake: float,
                        age: float,tyoura: float,time_in_state: float,
                        has_spouse: bool = False,is_spouse: bool = False):
        '''
        Siirtymä osa-aikaiseen työskentelyyn
        '''
        employment_status = 10 # switch to part-time work
        paid_wage,pt_factor,_ = self.get_paid_wage(raw_wage,employment_status,pt_action)
        tyoura += self.timestep
        time_in_state = self.timestep
        pinkslip = False
        tyoelake = tyoelake * self.elakeindeksi
        basis_wage=0

        return employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage

    def move_to_fulltime(self,raw_wage: float,pt_action: int,pension: float,tyoelake: float,age: float,time_in_state: float,tyoura: float,pinkslip: bool,
                    has_spouse:bool =False,is_spouse:bool =False):
        '''
        Siirtymä täysiaikaiseen työskentelyyn
        '''
        employment_status = 1 # töihin
        pinkslip = False
        paid_wage,_,_ = self.get_paid_wage(raw_wage,employment_status,pt_action)
        tyoura += self.timestep
        time_in_state = self.timestep
        tyoelake=tyoelake*self.elakeindeksi
        basis_wage=0

        return employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage

    def move_to_oa_fulltime(self,wage: float,pt_action: int,pension: float,age: float,kansanelake: float,
            tyoelake: float,employment_status: int,unemp_after_ra: float,scale_acc:bool =True,has_spouse: bool=False,is_spouse:bool =False):
        '''
        Siirtymä vanhuuseläkkeelle
        '''
        basis_wage=0

        if age >= self.min_retirementage:
            if employment_status in set([2,8,9]): # ve, ve+työ, ve+osatyö
                tyoelake = self.elakeindeksi*tyoelake
                kansanelake = kansanelake * self.kelaindeksi
                employment_status = 9
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)
            elif employment_status==3:
                raise ValueError('error: moved from disability to oa_fulltime')
                paid_wage = -1
            elif employment_status==4:
                # lykkäyskorotus
                tyoelake = tyoelake*self.elakeindeksi + pension
                if self.include_kansanelake:
                    # vähentämätön kansaneläke
                    kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse,disability=True)*12 # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',tyoelake,'kansanelake',kansanelake)
                else:
                    kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                pension=0
                unemp_after_ra = 0
                employment_status = 9
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)
            else:
                # lykkäyskorotus
                tyoelake = tyoelake*self.elakeindeksi + pension
                if self.include_kansanelake:
                    kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse)*12 # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',tyoelake,'kansanelake',kansanelake)
                else:
                    kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                pension=0
                unemp_after_ra = 0
                employment_status = 9
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)

            if paid_wage<1.0:
                print(f'state {employment_status} wage {wage} paid_wage {paid_wage} age {age} is_spouse {is_spouse}')
                self.render()

            time_in_state = self.timestep
            alkanut_ansiosidonnainen = 0
            ove_paid = False
        else: # työvoiman ulkopuolella
            time_in_state=0
            employment_status = 2
            wage=0
            time_in_state += self.timestep
            ove_paid = False
            paid_wage=0

        return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage

    def move_to_student(self,wage: float,pt_action: int,pension: float,tyoelake: float,age: float,time_in_state: float,tyoura: float,pinkslip: bool,g: int,karenssia_jaljella: float):
        '''
        Siirtymä opiskelijaksi
        Tässä ei muuttujien päivityksiä, koska se tehdään jo muualla!
        '''
        basis_wage=0
        employment_status = 12
        time_in_state = self.timestep
        pinkslip = False
        tyoelake=tyoelake*self.elakeindeksi
        until_student = self.comp_time_to_study(employment_status,age,g)
        #karenssia_jaljella=0

        paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)
        #if pt_factor>0:
        #    tyoura += self.timestep

        return employment_status,paid_wage,pension,tyoelake,time_in_state,pinkslip,basis_wage,until_student,karenssia_jaljella,pt_factor#,tyoura

    def move_to_oa_parttime(self,wage: float,pt_action: int,pension: float,age: float,kansanelake: float,tyoelake: float,employment_status: int,
            unemp_after_ra: float,scale_acc: bool=True,has_spouse: bool=False,is_spouse: bool =False):
        '''
        Siirtymä vanhuuseläkkeelle

        pension on tuleva eläke
        tyoelake on maksettava eläke
        kansaneläke on maksettava eläke, muuten se on 0
        '''
        basis_wage=0
        
        if age >= self.min_retirementage:
            if employment_status in set([2,8,9]): # ve, ve+työ, ve+osatyö
                tyoelake = self.elakeindeksi * tyoelake
                kansanelake = kansanelake * self.kelaindeksi
                employment_status = 8
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)
            elif employment_status==3:
                raise ValueError('error: moved from disability to oa_parttime')
                paid_wage = -1
            elif employment_status==4:
                # lykkäyskorotus
                tyoelake = tyoelake*self.elakeindeksi + pension
                if self.include_kansanelake:
                    # ei lykkäyskorotusta
                    kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse,disability=True)*12 # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',tyoelake,'kansanelake',kansanelake)
                else:
                    kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                pension=0
                employment_status = 8
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)
                unemp_after_ra = 0
            else:
                # lykkäyskorotus
                tyoelake = tyoelake*self.elakeindeksi + pension
                if self.include_kansanelake:
                    # lykkäyskorotus
                    kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse)*12 # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',tyoelake,'kansanelake',kansanelake)
                else:
                    kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                pension=0
                employment_status = 8
                unemp_after_ra = 0
                paid_wage,pt_factor,_ = self.get_paid_wage(wage,employment_status,pt_action)

            if paid_wage<1.0:
                print(f'state {employment_status} wage {wage} paid_wage {paid_wage} age {age} is_spouse {is_spouse}')
                self.render()

            time_in_state = self.timestep
            alkanut_ansiosidonnainen = 0
            ove_paid = False
        else: # työvoiman ulkopuolella
            time_in_state=0
            employment_status = 2
            wage=0
            time_in_state += self.timestep
            paid_wage=0
            ove_paid = False

        return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage

    def move_to_ove(self,employment_status: int,pension: float,tyoelake: float,ove_paid: bool,age: float,unemp_after_ra: float) -> Tuple[float,float,bool]:
        if not self.include_ove:
            return pension,tyoelake,False

        if ove_paid:
            print('Moving to OVE twice')
            raise NotImplementedError('failure')
            exit()

        if employment_status in set([2,3,8,9]): # ei eläkettä maksuun
            print('move_to_ove: From incorrect state',employment_status)
            raise NotImplementedError('failure')
            exit()
        else:
            tyoelake = tyoelake + self.scale_pension(self.ove_ratio*pension,age,scale=True,unemp_after_ra=unemp_after_ra)/self.elakeindeksi # ei eläkeindeksi tässä
            pension = (1-self.ove_ratio)*pension # *self.palkkakerroin, tässä ei indeksoida, koska pension_accrual hoitaa tämän
            ove_paid = True

        return pension,tyoelake,ove_paid

    def move_to_retirement(self,pension: float,age: float,kansanelake: float,tyoelake: float,employment_status: int,unemp_after_ra: float,
        all_acc: bool =True,scale_acc: bool =True,has_spouse: bool=False,is_spouse: bool =False, early: bool=False)  -> Tuple[int,float,float,float,float,float,bool,float,float,float]:
        '''
        Moving to retirement
        '''
        basis_wage=0
        time_in_state = 0.0
        if age >= self.max_retirementage:
            paid_wage=0
            if employment_status in set([2,8,9]): # ve, ve+työ, ve+osatyö
                # ei lykkäyskorotusta
                tyoelake = self.elakeindeksi*tyoelake+self.scale_pension(pension,age,scale=False,unemp_after_ra=unemp_after_ra)
                if self.include_kansanelake:
                    kansanelake = kansanelake * self.kelaindeksi
                else:
                    kansanelake = 0
                pension = 0
                employment_status = 2
            elif employment_status==3: # tk
                # do nothing
                employment_status=3
                tyoelake = self.elakeindeksi*tyoelake+self.scale_pension(pension,age,scale=False,unemp_after_ra=unemp_after_ra)
                if self.include_kansanelake:
                    kansanelake = kansanelake * self.kelaindeksi
                else:
                    kansanelake = 0
                pension = 0
            else: # ei vielä eläkkeellä
                # lykkäyskorotus
                tyoelake = tyoelake*self.elakeindeksi + pension
                if self.include_kansanelake:
                    kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse)*12 # ben-modulissa palkat kk-tasolla
                    if self.plotdebug:
                        print('tyoelake',tyoelake,'kansanelake',kansanelake)
                else:
                    kansanelake = 0
                # lykkäys ei vähennä kansaneläkettä
                tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                pension = 0
                employment_status = 2

            time_in_state = self.timestep
            alkanut_ansiosidonnainen = False
            ove_paid = False
            until_student,until_outsider=100,100
        elif age >= self.min_retirementage or (age >= self.min_retirementage_putki and employment_status == 4) or early:
            paid_wage=0
            if all_acc:
                if employment_status in set([2,8,9]): # ve, ve+työ, ve+osatyö
                    tyoelake = self.elakeindeksi*tyoelake
                    kansanelake = kansanelake * self.kelaindeksi
                    employment_status = 2
                elif employment_status==3: # tk
                    # do nothing
                    employment_status = 3
                    ove_paid=False
                    tyoelake = self.elakeindeksi * tyoelake
                    kansanelake = kansanelake * self.kelaindeksi
                elif employment_status==4: # putki
                    # lykkäyskorotus
                    tyoelake = tyoelake * self.elakeindeksi + pension
                    if self.include_kansanelake: # ei varhennnusvähennystä putken tapauksessa
                        kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse,disability=True)*12 # ben-modulissa palkat kk-tasolla
                        if self.plotdebug:
                            print('tyoelake',tyoelake,'kansanelake',kansanelake)
                    else:
                        kansanelake = 0
                    # lykkäys ei vähennä kansaneläkettä
                    tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                    pension=0
                    ove_paid=False
                    employment_status = 2
                else:
                    # lykkäyskorotus
                    tyoelake = tyoelake * self.elakeindeksi + pension
                    if self.include_kansanelake:
                        kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse)*12 # ben-modulissa palkat kk-tasolla
                        if self.plotdebug:
                            print('tyoelake',tyoelake,'kansanelake',kansanelake)
                    else:
                        kansanelake = 0
                    # lykkäys ei vähennä kansaneläkettä
                    tyoelake += (self.scale_pension(pension,age,scale=scale_acc,unemp_after_ra=unemp_after_ra) - pension)
                    pension=0
                    ove_paid=False
                    employment_status = 2
            elif employment_status in {8,9}: # ve, ve+työ, ve+osatyö
                tyoelake = self.elakeindeksi * tyoelake
                kansanelake = kansanelake * self.kelaindeksi
                employment_status = 2
            else:
                raise ValueError('move_to_retirement')

            time_in_state = self.timestep
            alkanut_ansiosidonnainen=0
            ove_paid = False
            until_student,until_outsider=100,100
        else: # työvoiman ulkopuolella
            raise ValueError('move_to_retirement: retired before retirement age!!!! age',age,'employment_status',employment_status)
            paid_wage=0
            ove_paid = True
            time_in_state = 0
            employment_status = 2
            wage = 0
            time_in_state += self.timestep
            until_student,until_outsider=100,100

        return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider

    def move_to_retdisab(self,pension: float,age: float,time_in_state: float,kansanelake: float,tyoelake: float,unemp_after_ra: float):
        '''
        Siirtymä vanhuuseläkkeelle, jossa ei voi tehdä työtä
        '''

        if age >= self.max_retirementage:
            # ei mene täsmälleen oikein
            tyoelake = self.elakeindeksi*tyoelake+self.scale_pension(pension,age,scale=False,unemp_after_ra=unemp_after_ra)
            kansanelake = kansanelake * self.kelaindeksi
            pension = 0
        else:
            tyoelake = self.elakeindeksi*tyoelake
            kansanelake = kansanelake * self.kelaindeksi

        basis_wage = 0
        employment_status = 3
        paid_wage = 0
        time_in_state = self.timestep
        #wage_reduction=0.9
        alkanut_ansiosidonnainen = 0
        until_student,until_outsider = 100,100

        return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,kansanelake,tyoelake,basis_wage,until_student,until_outsider

    def tyossaoloehto(self,toe: float,tyoura: float,age: float):
        '''
        täyttyykä työssäoloehto
        '''
        if toe >= self.ansiopvraha_toe:
            return True
        else:
            return False

    def setup_unempdays_left(self,porrastus: bool =False):
        '''
        valmistaudu toen porrastukseen
        '''
        if porrastus:
            self.comp_unempdays_left = self.comp_unempdays_left_nykytila # self.comp_unempdays_left_porrastus <- kestoa ei porrasteta
            self.paivarahapaivia_jaljella = self.paivarahapaivia_jaljella_nykytila # self.paivarahapaivia_jaljella_porrastus  <- kestoa ei porrasteta
            self.comp_toe_wage = self.comp_toe_wage_porrastus
        else:
            self.comp_unempdays_left = self.comp_unempdays_left_nykytila
            self.paivarahapaivia_jaljella = self.paivarahapaivia_jaljella_nykytila
            self.comp_toe_wage = self.comp_toe_wage_nykytila

    def comp_unempdays_left_nykytila(self,kesto: float,tyoura: float,age: float,toe: float,emp: int,alkanut_ansiosidonnainen: bool,toe58: bool,old_toe: float,printti: bool =False):
        '''
        Nykytilan mukainen jäljellä olevien työttämyyspäivärahapäivien laskenta
        '''
        if emp in set([2,3,8,9,13]):
            return 0

        if not self.get_kassanjasenyys():
            return 0

        toe_tayttyy = self.tyossaoloehto(toe,tyoura,age)

        if self.include_putki and (
            emp==4
            or (emp==0 and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki)
            or (emp in set ([1,10]) and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki and toe_tayttyy)
            ):
            return max(0,self.max_unemploymentbenefitage-age)

        if (not toe_tayttyy) and alkanut_ansiosidonnainen<1:
            return 0

        if toe_tayttyy:
            kesto=0

        if tyoura >= self.tyohistoria_vaatimus500 and age >= self.minage_500 and toe58:
            toekesto=max(0,self.apvkesto500-kesto)
        elif tyoura >= self.tyohistoria_vaatimus:
            toekesto=max(0,self.apvkesto400-kesto)
        else:
            toekesto=max(0,self.apvkesto300-kesto)

        return max(0,min(toekesto,self.max_unemploymentbenefitage-age))

    def paivarahapaivia_jaljella_nykytila(self,kesto: float,tyoura: float,age: float,toe58: bool,toe: float):
        '''
        Onko työttämyyspäivärahapäiviä jäljellä?
        '''
        if age >= self.max_unemploymentbenefitage:
            return False

        if not self.get_kassanjasenyys():
            return False

        if ((tyoura >= self.tyohistoria_vaatimus500 and kesto >= self.apvkesto500 and age >= self.minage_500 and toe58) \
            or (tyoura >= self.tyohistoria_vaatimus and kesto >= self.apvkesto400 and (age<self.minage_500 or tyoura<self.tyohistoria_vaatimus500 or (not toe58))) \
            or (tyoura<self.tyohistoria_vaatimus and kesto >= self.apvkesto300)):
            return False
        else:
            return True

    def comp_unempdays_left_porrastus(self,kesto: float,tyoura: float,age: float,toe: float,emp: int,alkanut_ansiosidonnainen: bool,
                                      toe58: bool,old_toe: float,printti: bool=False):
        if emp in set([2,3,8,9,13]):
            return 0

        if emp==4:
            return max(0,self.max_unemploymentbenefitage-age)

        if not self.get_kassanjasenyys():
            return 0

        if (not self.tyossaoloehto(toe,tyoura,age)) and alkanut_ansiosidonnainen<1:
            return 0

        if self.tyossaoloehto(toe,tyoura,age):
            kesto=0

        if tyoura >= self.tyohistoria_vaatimus500 and age >= self.minage_500 and toe58 and not self.porrastus500:
            ret=max(0,self.apvkesto500-kesto)
        else:
            scale=21.5*12
            if self.porrastus500:
                t2=np.floor(old_toe*2)/2
                toekesto_raw=min(500,max(0,t2-0.5)*200+200)/scale
            else:
                if old_toe>=20/12:
                    toekesto_raw=400/scale
                elif old_toe>=15/12:
                    toekesto_raw=300/scale
                elif old_toe>=10/12:
                    toekesto_raw=200/scale
                elif old_toe>=5/12:
                    toekesto_raw=100/scale
                else:
                    toekesto_raw=0
                #toekesto_raw=max(0,min(toe,21/12)-0.5)*20/(21.5)+100/scale

            toekesto=np.round(toekesto_raw/self.timestep)*self.timestep

            ret=max(0,toekesto-kesto)

        return max(0,min(ret,self.max_unemploymentbenefitage-age))

    def toe_porrastus_kesto(self,kesto: float,toe: float,tyoura: float):
        if toe<0.5:
            return False

        scale=21.5*12
        if self.porrastus500:
            t2=np.floor(toe*2)/2
            toekesto_raw=min(500,max(0,t2-0.5)*200+200)/scale
        else:
            if toe>=20/12:
                toekesto_raw=400/scale
            elif toe>=15/12:
                toekesto_raw=300/scale
            elif toe>=10/12:
                toekesto_raw=200/scale
            elif toe>=5/12:
                toekesto_raw=100/scale
            else:
                toekesto_raw=0
            #toekesto_raw=max(0,min(toe,21/12)-0.5)*20/(21.5)+100/scale

        toekesto=np.round(toekesto_raw/self.timestep)*self.timestep

        if kesto<toekesto:
            return True
        else:
            return False

    def paivarahapaivia_jaljella_porrastus(self,kesto: float,tyoura: float,age: float,toe58: bool,toe: float):
        if age >= self.max_unemploymentbenefitage:
            return False

        if (tyoura >= self.tyohistoria_vaatimus500 and kesto >= self.apvkesto500 and age >= self.minage_500 and toe58 and not self.porrastus500) \
            or ((not self.toe_porrastus_kesto(kesto,toe,tyoura)) and (age<self.minage_500 or tyoura<self.tyohistoria_vaatimus500 or (not toe58))):
            return False
        else:
            return True

    def update_unempwage_basis(self,unempwage_basis,unempwage,use80percent):
        '''
        Tähän 80% sääntä (jos edellisestä uudelleenmäärittelystä alle vuosi, 80% suojaosa)
        '''
        if use80percent:
            return max(unempwage_basis*0.8,unempwage)
        else:
            return unempwage

    def move_to_unemp(self,pension: float,old_wage: float,age: float,kansanelake: float,tyoelake: float,toe: float,toekesto: float,irtisanottu: bool,tyoura: float,
                    used_unemp_benefit: float,unemp_after_ra: float,unempwage: float,unempwage_basis: float,alkanut_ansiosidonnainen: bool,toe58: bool,
                    ove_paid: bool,has_spouse: bool,is_spouse: bool,humancapital: float,karenssia_jaljella: float,estäväetuus: bool=False):
        '''
        Siirtymä työttämyysturvalle
        '''
        basis_wage=0
        if age >= self.min_retirementage: # ei uusia työttämiä enää alimman ve-iän jälkeen, vanhat jatkavat
            pinkslip = False
            employment_status=0
            unempwage_basis=0
            alkanut_ansiosidonnainen = False
            used_unemp_benefit = 0
            karenssia_jaljella=0
            paid_wage=0

            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)

            return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                   used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                   alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage
        else:
            tehto = self.tyossaoloehto(toe,tyoura,age)
            if (tehto or alkanut_ansiosidonnainen>0) and self.get_kassanjasenyys() and not estäväetuus:
                if tehto:
                    kesto=0
                    used_unemp_benefit=0
                    if age>=58 and self.suojasaanto_toe58: # suojasääntö 58v täyttäneille
                        unempwage_basis=max(unempwage,self.update_unempwage_basis(unempwage_basis,unempwage,False))
                    else:
                        if self.infostate_check_aareset(age,is_spouse=is_spouse):
                            unempwage_basis = self.update_unempwage_basis(unempwage_basis,unempwage,True)
                        else:
                            unempwage_basis = self.update_unempwage_basis(unempwage_basis,unempwage,False)
                    self.infostate_set_enimmaisaika(age,is_spouse=is_spouse) # resetoidaan enimmäisaika

                    jaljella = self.paivarahapaivia_jaljella(kesto,tyoura,age,toe58,toekesto)
                else:
                    kesto=used_unemp_benefit
                    if self.porrasta_toe:
                        jaljella = self.paivarahapaivia_jaljella(kesto,tyoura,age,toe58,self.comp_oldtoe(is_spouse=is_spouse))
                    else:
                        jaljella = self.paivarahapaivia_jaljella(kesto,tyoura,age,toe58,toekesto) # toe ei vaikuta

                if jaljella: # jos ei kassanjäsen, ei voi olla jäljellä
                    employment_status = 0 # siirto ansiosidonnaiselle
                    if karenssia_jaljella < 0.01:
                        if age < 25: # alle 25 vuotiaalle tiukemmat opiskeluvaateet
                            studies = humancapital # self.comp_studenttime(is_spouse=is_spouse)
                            if studies > 2.5 or alkanut_ansiosidonnainen>0: 
                                if irtisanottu>0 or alkanut_ansiosidonnainen>0: # muuten ei oikeutta ansiopäivärahaan karenssin vuoksi
                                    used_unemp_benefit += self.timestep
                                    karenssia_jaljella=0.0
                                else:
                                    karenssia_jaljella=0.25 / 3 # 90 pv -> 30 pv
                            else:
                                karenssia_jaljella = 21/52 # max 21 viikkoa
                        else:
                            if irtisanottu>0 or alkanut_ansiosidonnainen>0: # muuten ei oikeutta ansiopäivärahaan karenssi vuoksi
                                used_unemp_benefit += self.timestep
                                karenssia_jaljella = 0.0
                            else:
                                karenssia_jaljella=0.25 / 3 # 90 pv # ei enää näin kovia anneta
                    alkanut_ansiosidonnainen = True
                else: # kassan jäsen, mutta päivät loppu
                    if self.include_putki and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki:
                        employment_status = 4 # siirto lisäpäiville
                        used_unemp_benefit += self.timestep
                        karenssia_jaljella=0.0
                        alkanut_ansiosidonnainen = True
                    else:
                        if age < 25: # alle 25 vuotiaalle tiukemmat opiskeluvaateet
                            studies = studies = humancapital # self.comp_studenttime(is_spouse=is_spouse)
                            if studies > 2.5: 
                                employment_status = 13 # siirto työmarkkinatuelle
                                unempwage_basis=0
                                alkanut_ansiosidonnainen = False
                                karenssia_jaljella=0
                            else:
                                employment_status = 13 # siirto työmarkkinatuelle
                                unempwage_basis=0
                                alkanut_ansiosidonnainen = False
                                karenssia_jaljella = 21/52 # 0.25 / 3 # 90 pv # ei enää näin kovia anneta
                        else:
                            employment_status = 13 # siirto työmarkkinatuelle
                            unempwage_basis=0
                            alkanut_ansiosidonnainen = False
                            karenssia_jaljella=0

            else:
                employment_status = 13 # siirto työmarkkinatuelle
                alkanut_ansiosidonnainen = False
                unempwage_basis=0
                if karenssia_jaljella<0.01:
                    if age < 25: # alle 25 vuotiaalle tiukemmat opiskeluvaateet, and not estäväetuus ??
                        studies = humancapital # self.comp_studenttime(is_spouse=is_spouse)
                        if studies > 2.5: 
                            if irtisanottu>0: # muuten ei oikeutta tm-tukeen karenssin vuoksi
                                karenssia_jaljella = 0.0
                            else:
                                karenssia_jaljella = 0.25 / 3 # 90 pv -> 30 pv
                        else:
                            karenssia_jaljella = 21/52 # max 21 viikkoa ~24 viikkoa
                    else:
                        if irtisanottu>0: # muuten ei oikeutta tm-tukeen karenssin vuoksi
                            karenssia_jaljella = 0.0
                        else:
                            karenssia_jaljella = 0.25 / 3 # 90 pv -> 30 pv

            #time_in_state=0
            paid_wage=0

            time_in_state = self.timestep

            pinkslip = irtisanottu

        return employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
               used_unemp_benefit,pinkslip,unemp_after_ra,\
               unempwage_basis,alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage

    def update_karenssi(self,karenssia_jaljella: float):
        karenssia_jaljella=max(0,karenssia_jaljella-self.timestep)
        return karenssia_jaljella

    def move_to_outsider(self,pension: float,tyoelake: float,age: float, g: int,puoliso: bool,moved: bool=False):
        '''
        Siirtymä työvoiman ulkopuolelle
        '''
        employment_status = 11 # switch
        time_in_state = self.timestep
        pinkslip,paid_wage,basis_wage,karenssia_jaljella = False,0,0,0  # karenssi jos siirtyy työttömäksi
        until_outsider = self.comp_time_to_outsider(employment_status,age,g,puoliso)

        if not moved:
            tyoelake=tyoelake*self.elakeindeksi

        return employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage,until_outsider,karenssia_jaljella

    def move_to_svraha(self,old_paid_wage: float,age: float,pension: float,tyoelake: float,kansanelake: float,ove_paid: bool,is_spouse: bool,life_left: float,pinkslip: bool):
        '''
        Siirtymä sairaspäivärahalle aktiivista, ei eläkkeeltä
        '''
        employment_status = 14 # sv-päiväraha
        kansanelake = kansanelake * self.kelaindeksi
        basis_wage = self.infostate_comp_svpaivaraha_1v(is_spouse=is_spouse)
        paid_wage,pt_factor,_ = self.get_paid_wage(0,employment_status,0,old_paid_wage,0)
        tyoelake = tyoelake*self.elakeindeksi
        time_in_state = self.timestep
        #pinkslip = True # ei karenssia jos siirty työttömäksi
        until_disab = 1.0 # self.comp_until_disab(g,age,state=employment_status)

        return employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip

    def move_to_disab(self,pension: float,old_paid_wage: float,age: float,unemp_after_ra: float,kansanelake: float,tyoelake: float,ove_paid: bool,has_spouse: bool,children_under18: int,is_spouse: bool,life_left: float,pinkslip: bool):
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä
        '''
        if age<self.max_svbenefitage: # ensisijaisuusaika sv-päivärahaa
            return self.move_to_svraha(old_paid_wage,age,pension,tyoelake,kansanelake,ove_paid,is_spouse,life_left,pinkslip)
        else:
            return self.move_to_disab_state(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left)

    def move_to_disab_state(self,pension: float,old_wage: float,age: float,unemp_after_ra: float,kansanelake: float,
            tyoelake: float,ove_paid: bool,has_spouse: bool,children_under18: int,is_spouse: bool,life_left: float):
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä
        '''
        employment_status = 3 # tk
        paid_wage=0
        basis_wage=0
        if age<self.min_retirementage:
            wage5y,realwage = self.infostate_comp_5y_ave_wage(is_spouse=is_spouse)
            if is_spouse:
                self.spouse_dis_wage5y = realwage/5
            else:
                self.main_dis_wage5y = realwage/5

            if realwage > self.min_disab_tulevaaika: # oikeus tulevaan aikaan, tosin tässä 5v ajalta laskettuna
                if self.retage70:
                    if self.tulevaaika70:
                        basis_wage = self.elinaikakerroin*(pension)+self.acc/self.timestep*wage5y*max(0,self.min_retirementage-age) # FIXME 2027
                    else:
                        basis_wage = self.elinaikakerroin*(pension)+self.acc/self.timestep*wage5y*max(0,min(65,self.min_retirementage)-age) # FIXME 2027
                else:
                    basis_wage = self.elinaikakerroin*(pension)+self.acc/self.timestep*wage5y*max(0,self.min_retirementage-age) # FIXME 2027
                tyoelake=(tyoelake+basis_wage)*self.elakeindeksi
            else:
                tyoelake=(tyoelake+self.elinaikakerroin*pension)*self.elakeindeksi

            if self.include_kansanelake:
                kansanelake = self.ben.laske_kansanelake(age,tyoelake/12,1-has_spouse,disability=True,lapsia=children_under18)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake,'kansanelake',kansanelake)
                    if realwage > self.min_disab_tulevaaika:
                        print('disab',realwage,self.min_disab_tulevaaika)
                    else:
                        print('disab',realwage,self.min_disab_tulevaaika,' EI TULEVAA AIKAA')
            else:
                kansanelake = 0

            pension=0
            alkanut_ansiosidonnainen=0
            time_in_state = self.timestep
            ove_paid = False # ?? oikein??
        else:
            # siirtymä vanhuuseläkkeelle, lykkäyskorotus, ei tulevaa aikaa
            tyoelake = tyoelake*self.elakeindeksi + pension
            if self.include_kansanelake:
                kansanelake = self.ben.laske_kansanelake(age,tyoelake*self.elinaikakerroin/12,1-has_spouse,lapsia=children_under18)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake,'kansanelake',kansanelake)
            else:
                kansanelake = 0
            # lykkäys ei vähennä kansaneläkettä
            tyoelake += (self.scale_pension(pension,age,scale=True,unemp_after_ra=unemp_after_ra) - pension)
            pension=0

            time_in_state = self.timestep
            alkanut_ansiosidonnainen=0
            ove_paid = False
            #wage_reduction=0.60 # vastaa määritelmää

        until_disab=100.0
        until_student=100.0
        until_outsider=100.0
        life_left = life_left # should be self.comp_life_left(group,age,3) but group is not known
        pinkslip = False

        # tässä pitäisi päivittää myös elinaika
        return employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip #,until_student,until_outsider

    def comp_familypension(self,has_spouse: bool,de_emp_state: int,spouse_empstate: int,de_paid_pension: float,de_pension: float,age: float,
                            spouse_paid_pension: float,spouse_pension: float,children_under18: int,recipient_is_spouse: bool):
        '''
        Siirtymä työkyvyttämyyseläkkeelle aktiivista, ei eläkkeeltä
        '''
        if spouse_empstate==15:
            return 0

        if not has_spouse:
            return spouse_paid_pension

        if de_emp_state in set([2,3,8,9]):
            add_pension=0.5*de_paid_pension
        elif age<self.min_retirementage:
            dis_wage5y,_ = self.infostate_comp_5y_ave_wage(is_spouse=not recipient_is_spouse)
            dis_pension=(de_paid_pension+self.elinaikakerroin*(de_pension+self.acc/self.timestep*dis_wage5y*max(0,self.min_retirementage-age)))*self.elakeindeksi
            add_pension=0.5*dis_pension
        else:
            tyoelake = de_paid_pension*self.elakeindeksi + self.scale_pension(de_pension,age,scale=True,unemp_after_ra=0)
            add_pension=0.5*tyoelake

        if spouse_empstate in set([2,3,8,9]):
            omaelake = spouse_paid_pension
        elif age<self.min_retirementage:
            oma_wage5y,_ = self.infostate_comp_5y_ave_wage(is_spouse=recipient_is_spouse)
            omaelake=(spouse_paid_pension+self.elinaikakerroin*(spouse_pension+self.acc/self.timestep*oma_wage5y*max(0,self.min_retirementage-age)))*self.elakeindeksi
        else:
            omaelake = spouse_paid_pension*self.elakeindeksi + self.scale_pension(spouse_pension,age,scale=True,unemp_after_ra=0)

        vahennysperuste = 732.50*12
        vahennys = 0.5*max(0,omaelake-vahennysperuste)
        leskenelake = max(0,add_pension-vahennys)

        if self.plotdebug:
            print(f'puolison tyoelake {omaelake} ja leskenelake {leskenelake}')

        spouse_paid_pension += leskenelake

        return spouse_paid_pension

    def move_to_deceiced(self):
        '''
        Siirtymä tilaan kuollut
        '''
        employment_status = 15 # deceiced
        wage = 0
        pension = 0
        tyoelake_maksussa = 0
        time_in_state = 0
        alkanut_ansiosidonnainen = 0
        puoliso = False
        basis_wage = 0
        kansanelake = 0
        humancapital = 0

        if self.mortplot:
            self.plotdebug=True

        return employment_status,pension,wage,time_in_state,puoliso,tyoelake_maksussa,kansanelake,basis_wage,humancapital

    def move_to_kht(self,pension: float,tyoelake: float,old_wage: float,age: float):
        '''
        Siirtymä kotihoidontuelle
        '''
        employment_status = 7 # kotihoidontuelle
        tyoelake=tyoelake*self.elakeindeksi
        pinkslip = False # karenssi jos siirtyy työttömäksi
        paid_wage=0
        basis_wage=0

        time_in_state = self.timestep

        return employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage

    def move_to_fatherleave(self,pension: float,tyoelake: float,age: float,is_spouse : bool,old_paid_wage: float):
        '''
        Siirtymä isyysvapaalle
        '''

        #self.infostate_add_child(age) # only for the mother
        employment_status = 6 # isyysvapaa
        time_in_state = 0
        basis_wage = self.infostate_comp_svpaivaraha_1v(is_spouse=is_spouse)
        paid_wage,pt_factor,_ = self.get_paid_wage(0,employment_status,0,old_paid_wage,0)
        tyoelake = tyoelake*self.elakeindeksi
        time_in_state += self.timestep
        pinkslip = False # karenssi jos siirtyy työttömäksi
        paid_wage=0

        return employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage

    def move_to_motherleave(self,pension: float,tyoelake: float,age: float,is_spouse : bool,old_paid_wage: float):
        '''
        Siirtymä äitiysvapaalle
        '''
        employment_status = 5 # äitiysvapaa
        time_in_state = 0
        basis_wage = self.infostate_comp_svpaivaraha_1v(is_spouse=is_spouse)
        paid_wage,pt_factor,_ = self.get_paid_wage(0,employment_status,0,old_paid_wage,0)
        tyoelake = tyoelake*self.elakeindeksi
        time_in_state += self.timestep
        pinkslip = False # karenssi jos siirtyy työttömäksi

        return employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage

    def under_unemp_ft_reemp_rate(self,intage: int,g: int,career: float,s: float):
        vrt = self.unemp_reemp_ft_prob[intage,g]
        if intage<50:
            if career>2.0 and career<=15.0:
                vrt += 0.04            
            elif career>15.0:
                vrt += 0.08
        elif intage<60:
            if career>10.0:
                vrt += 0.04
        else:
            if career>20.0:
                vrt += 0.02

        if s<vrt:
            return True
        else:
            return False

    def under_unemp_pt_reemp_rate(self,intage: int,g: int,career: float,s: float):
        vrt = self.unemp_reemp_pt_prob[intage,g]
        if intage<25:
            if career>1.0 and career<=5.0:
                vrt += 0.05            
            elif career>5.0:
                vrt += 0.10
        elif intage<55:
            if career>2.0 and career<=15.0:
                vrt += 0.05            
            elif career>15.0:
                vrt += 0.10
        elif intage<65:
            if career>10.0:
                vrt += 0.05
        else:
            if career>20.0:
                vrt += 0.05

        if s<vrt:
            return True
        else:
            return False


    def stay_unemployed(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa työtön (0)
        '''
        time_in_state += self.timestep
        karenssia_jaljella = max(0,karenssia_jaljella-self.timestep)

        # if the aim is to be employed, there is a definite age-dependent probability that a person is reemployed
        if  self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif (action == 3 or (action==2 and age < self.min_retirementage) or action == 4):
                if not self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if age >= self.max_unemploymentbenefitage:
            # karttuma vanhan palkan mukaan myös tässä
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider\
                 = self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action == 0:# or action == 5:
            employment_status = 0 # unchanged

            if self.porrasta_toe:
                oldtoe = self.comp_oldtoe(is_spouse=is_spouse)
            else:
                oldtoe=0

            #if action == 5 and (not ove_paid) and (age >= self.min_ove_age):
            #    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

            kesto=used_unemp_benefit
            tyoelake=tyoelake*self.elakeindeksi

            if not self.paivarahapaivia_jaljella(kesto,tyoura,age,toe58,oldtoe):
                if self.include_putki and age >= self.min_tyottputki_ika and tyoura >= self.tyohistoria_tyottputki:
                    employment_status = 4 # siirto lisäpäiville
                    used_unemp_benefit += self.timestep
                else:
                    employment_status = 13 # siirto työmarkkinatuelle
                    alkanut_ansiosidonnainen=False
            else:
                used_unemp_benefit += self.timestep # sic!

            if age >= self.min_retirementage:
                unemp_after_ra += self.timestep

        elif action == 1: # kokoaikatyö
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
        elif action == 3: # osatyö 50%
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 2:
            if age >= self.min_retirementage: # ve
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                    self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            elif children_under3>0:
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            else:
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                    self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                # no ove here to keep code simple
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            raise ValueError('stay_unemployed')

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
            pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
            alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
            until_student,until_outsider,life_left,humancapital

    def stay_tyomarkkinatuki(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa työmarkkinatuki (13)
        '''
        time_in_state += self.timestep
        karenssia_jaljella = max(0,karenssia_jaljella-self.timestep)

        if  self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif (action == 3 or (action==2 and age < self.min_retirementage) or action == 4):
                if not self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if age >= self.max_unemploymentbenefitage:
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse) # FIXME
        elif action == 0:# or action == 5:
            employment_status = 13 # unchanged

            #if action == 5 and (not ove_paid) and (age >= self.min_ove_age):
            #    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

            tyoelake=tyoelake*self.elakeindeksi

            if age >= self.min_retirementage:
                unemp_after_ra += self.timestep

        elif action == 1: #
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
        elif action == 3: # osatyö 50%
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 2:
            if age >= self.min_retirementage: # ve
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                    self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            elif children_under3>0:
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            else: # move to ove, do no change state
                if (not ove_paid) and (age >= self.min_ove_age):
                    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

                tyoelake=tyoelake*self.elakeindeksi

                if age >= self.min_retirementage:
                    unemp_after_ra += self.timestep

                #employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                #    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                    self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            raise ValueError('stay_tyomarkkinatuki')

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_pipeline(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa työttämyysputki (4)
        '''
        time_in_state += self.timestep
        #karenssia_jaljella=0


        if self.unemp_limit_reemp and self.randomness:
            if (action == 1):
                if not self.under_unemp_ft_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g]:
                    if self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 3
                    else:
                        action = 0
            elif (action == 3 or (action==2 and age < self.min_retirementage) or action == 4):
                if not self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g]:
                    action = 0

        if age >= self.max_unemploymentbenefitage:
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action == 0: # or action == 5:
            employment_status  = 4 # unchanged

            tyoelake=tyoelake*self.elakeindeksi
            used_unemp_benefit += self.timestep
            if age >= self.min_retirementage:
                unemp_after_ra += self.timestep
        elif action == 1:
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
        elif action == 3:
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action==2:
            if age >= self.min_retirementage_putki:
                if age < self.min_retirementage:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                        self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,all_acc=True,scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
                else:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                        self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
                pinkslip = False
            else:
                # stay in state, but get ove
                employment_status  = 4 # unchanged

                if (not ove_paid) and (age >= self.min_ove_age):
                    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

                tyoelake=tyoelake*self.elakeindeksi
                used_unemp_benefit += self.timestep
                if age >= self.min_retirementage:
                    unemp_after_ra += self.timestep
        elif action == 4: # osatyö 50% + ve
            if age >= self.min_retirementage: # ve
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                    self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                # no ove here to keep code simple
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            print('error 1: ',action)

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_fulltime(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa töissä (1)
        '''
        time_in_state += self.timestep
        karenssia_jaljella=0
        if sattuma[1]<self.pinkslip_intensity[g,intage]:
            if age<self.min_retirementage:
                pinkslip = True
                action = 1 # unemp
            else:
                pinkslip = False
                action = 2 # ve
        else:
            pinkslip = False

        #if action == 3: # or (action == 4 and age < self.min_ove_age):
        #    if sattuma[7]>self.fulltime_pt_prob and self.randomness:
        #        action = 0
        if action == 0: # or action == 5:
            employment_status = 1 # unchanged

            #if action == 5 and (not ove_paid) and (age>self.min_ove_age):
            #    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

            tyoelake = tyoelake*self.elakeindeksi
            tyoura += self.timestep
        elif action == 1: # työttömäksi
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                    used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
        elif action == 3: # osatyö
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,0)
        elif action==2:
            if age >= self.min_retirementage:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                    self.move_to_retirement(pension,age,kansanelake,tyoelake,
                        employment_status,unemp_after_ra,has_spouse=has_spouse,is_spouse=is_spouse,all_acc=True,scale_acc=True)
            elif children_under3>0:
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            else:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                    used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,alkanut_ansiosidonnainen,\
                    karenssia_jaljella,ove_paid,basis_wage=\
                    self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                        used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
        elif action == 4: # ve / ove
            if age >= self.min_retirementage:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                    self.move_to_oa_fulltime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                if (not ove_paid) and (age >= self.min_ove_age):
                    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

                employment_status = 1 # unchanged

                tyoelake=tyoelake*self.elakeindeksi
                tyoura += self.timestep
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            print('error 12')

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
              pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
              alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
              until_student,until_outsider,life_left,humancapital

    def stay_disabled(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):

        '''
        Pysy tilassa työkyvytön (4)
        '''
        time_in_state += self.timestep
        karenssia_jaljella = 0
        if age >= self.min_retirementage:
            employment_status = 3 # ve
        else:
            employment_status = 3 # unchanged

        tyoelake = tyoelake*self.elakeindeksi

        if math.isclose(time_in_state,5.0) and age<55.0:
            # kertakorotus
            if age<31:
                korotus = 1.25
            else:
                korotus = 1.25-0.01*max(0,age-31.0)
            tyoelake = tyoelake*korotus

        if pension>0:
            if age >= self.max_retirementage:
                tyoelake = tyoelake+self.scale_pension(pension,age,scale=False)/self.elakeindeksi
                pension = 0

        #wage=0
        kansanelake = kansanelake*self.kelaindeksi

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_retired(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa vanhuuseläke (2)
        '''
        karenssia_jaljella=0
        #if age >= self.min_retirementage: # ve
        time_in_state += self.timestep

        if self.randomness and self.unemp_limit_reemp:
            if (action in set([1,2])):
                if not self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_pt_prob[intage,g] and self.randomness:
                    action = 0
            elif (action in set([3,4])):
                if not self.under_unemp_ft_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]>self.unemp_reemp_ft_prob[intage,g] and self.randomness:
                    if self.under_unemp_pt_reemp_rate(intage,g,tyoura,sattuma[7]): #sattuma[7]<self.unemp_reemp_pt_prob[intage,g]:
                        action = 1
                    else:
                        action = 0

        if age >= self.max_retirementage and pension>0:
            employment_status = 2 # unchanged
            tyoelake = tyoelake+self.scale_pension(pension,age,scale=False,unemp_after_ra=unemp_after_ra)/self.elakeindeksi
            pension = 0
            kansanelake = kansanelake 

        if action == 0:
            employment_status = 2 # unchanged
            tyoelake = self.elakeindeksi*tyoelake
            kansanelake = kansanelake * self.kelaindeksi
        elif action in (1,2):
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,0,
                    scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action in (3,4):
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                self.move_to_oa_fulltime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,0,
                    scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse) # type: ignore
        elif action == 11:
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,kansanelake,tyoelake,basis_wage,until_student,until_outsider=\
                self.move_to_retdisab(pension,age,time_in_state,kansanelake,tyoelake,unemp_after_ra)
        else:
            print('error 221, action {} age {}'.format(action,age))

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_motherleave(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa äitiysvapaa (5)
        '''
        #exit_prb=np.random.uniform(0,80_000)
        karenssia_jaljella=0
        if time_in_state >= self.aitiysvapaa_kesto or sattuma[5] < self.aitiysvapaa_pois:
            if time_in_state >= self.aitiysvapaa_kesto and sattuma[7] < self.nainen_jatkaa_kotihoidontuelle:
                action = 3

            until_outsider = self.comp_time_to_outsider(5,age,g,has_spouse) # state 5 is not 11
            until_student = self.comp_time_to_study(5,age,g)

            pinkslip = False # karenssi, jos eroaa
            if action == 0:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                    used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,alkanut_ansiosidonnainen,\
                    karenssia_jaljella,ove_paid,basis_wage =\
                    self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                        used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
            elif action == 1: #
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
            elif action in (2,3): #
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            elif action == 4:
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
            elif action == 11: # tk
                employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                    self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
                pinkslip = False
            else:
                print('Error 21')
        else:
            tyoelake = tyoelake*self.elakeindeksi
            time_in_state += self.timestep

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_fatherleave(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa isyysvapaa (6)
        '''
        karenssia_jaljella=0
        if time_in_state >= self.isyysvapaa_kesto:
            until_outsider = self.comp_time_to_outsider(6,age,g,has_spouse) # state 6 is not 11
            until_student = self.comp_time_to_study(0,age,g)

            if sattuma[7]<self.mies_jatkaa_kotihoidontuelle:
                action = 3

            pinkslip = False # karenssi, jos eroaa
            if action == 0:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                    used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                    alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                    self.move_to_unemp(pension, old_paid_wage, age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                        used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
            elif action == 1: #
                # ei vaikutusta palkkaan
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,0,tyoura,pinkslip)
            elif action in (2,3): #
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            elif action == 4:
                employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                    self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,0)
            elif action == 11: # tk
                employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                    self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,bool(has_spouse),children_under18,is_spouse,life_left,pinkslip)
            else:
                print('Error 23')
        else:
            tyoelake=tyoelake*self.elakeindeksi
            time_in_state += self.timestep

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_kht(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa kotihoidontuki (0)
        '''
        karenssia_jaljella=0

        if (action == 0) and (time_in_state>self.kht_kesto or children_under3<1) and not self.perustulo: # jos etuus loppuu ja yritys jäädä etuudelle, siirtymä satunnaisesti
            if self.randomness:
                s=sattuma[5] #np.random.uniform()
            else:
                s=0

            if s < 0.20: # työttömäksi
                action = 1
            elif s < 0.40: # töihin
                action = 2
            else: # osa-aikatöihin
                action = 3

        if age >= self.min_retirementage: # ve
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
        elif (action == 0) and ((time_in_state <= self.kht_kesto and children_under3>0) or (self.perustulo and children_under18>0)): # jos perustulo, ei aikarajoitetta
            employment_status = 7 # stay
            time_in_state += self.timestep
            tyoelake = tyoelake*self.elakeindeksi
        elif action in (1,4): #
            pinkslip = False # karenssia
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                    used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
        elif action == 2: # töihin
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
        elif action == 3: # osa-aikatöihin
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            print('Error 25')

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_student(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                    kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                    tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                    unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                    toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                    until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa opiskelija (12)
        '''

        pinkslip = False # karenssia
        #karenssia_jaljella=0
        humancapital += self.timestep

        if age >= self.min_retirementage:
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            unempwage_basis,alkanut_ansiosidonnainen=0,False
        else:
            # after at most 10 years, move out of being a student
            if until_student > 0 and time_in_state < 10:
                employment_status = 12 # unchanged
                time_in_state += self.timestep
                tyoelake = tyoelake*self.elakeindeksi
            else:
                if (action == 0) and self.unemp_limit_reemp: # and intage<40:
                    if sattuma[7] > self.student_reemp_ft_prob[intage,g] and self.randomness:
                        if sattuma[7] < self.student_reemp_pt_prob[intage,g]:
                            action = 3
                        else:
                            action = 2
                    else:
                        action = 0
                elif (action in {3,4,5}) and self.unemp_limit_reemp: # and intage<40:
                    if sattuma[7]>self.student_reemp_pt_prob[intage,g] and self.randomness:
                        action = 2

                until_student = self.comp_time_to_study(0,age,g) # state 0 is not state 11
                if action == 0: #
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,0,tyoura,pinkslip)
                elif action == 1: #
                    if children_under3>0:
                        employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
                    else:
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                            used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                            alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                            self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                                used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella,estäväetuus=True)
                elif action == 2:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                        used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                        alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                        self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                            used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella,estäväetuus=True)
                elif action in (3,4,5):
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
                elif action == 11: # tk
                    employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                        self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
                else:
                    print('error 29: ',action)

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_oa_parttime(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa ve+(osa-aikatyö) (0)
        '''

        karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_intensity[g,intage]:
            action = 4 # ve:lle
            pinkslip = True

        if (action in {2,3}) and self.unemp_limit_reemp:
            if sattuma[7]>self.parttime_fullemp_prob[intage,g] and self.randomness: # FIXME
                action = 0

        if action == 0: # jatkaa osa-aikatöissä, ei voi saada työttämyyspäivärahaa
            employment_status = 8 # unchanged
            time_in_state += self.timestep
            tyoelake = self.elakeindeksi * tyoelake
            kansanelake = kansanelake * self.kelaindeksi
        elif action in (2,3): # jatkaa täysin töissä, ei voi saada työttämyyspäivärahaa
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                self.move_to_oa_fulltime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                        0,scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action in (1,4): # eläkkeelle, eläkeaikana karttunutta eläkettä ei vielä maksuun
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    0,all_acc=False,scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action == 11:
            # no more working, move to "disab" with no change in paid_pension
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,kansanelake,tyoelake,basis_wage,until_student,until_outsider=\
                self.move_to_retdisab(pension,age,time_in_state,kansanelake,tyoelake,unemp_after_ra)
        else:
            print('error 14, action {} age {}'.format(action,age))

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_oa_fulltime(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int ,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa ve+työ (9)
        '''

        karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_intensity[g,intage]:
            action = 4 # ve:lle
            pinkslip = True

        if action == 0: # jatkaa töissä, ei voi saada työttämyyspäivärahaa
            employment_status = 9 # unchanged
            time_in_state += self.timestep
            tyoelake = tyoelake * self.elakeindeksi
            kansanelake = kansanelake * self.kelaindeksi
        elif action in (1,2): # jatkaa osa-aikatöissä, ei voi saada työttämyyspäivärahaa
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,0,
                    scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action in (3,4): # eläkkeelle, eläkeaikana karttunutta eläkettä ei vielä maksuun
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,0,
                    all_acc=False,scale_acc=False,has_spouse=has_spouse,is_spouse=is_spouse)
        elif action == 11:
            # no more working, move to "disab" with no change in paid_pension
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,kansanelake,tyoelake,basis_wage,until_student,until_outsider=\
                self.move_to_retdisab(pension,age,time_in_state,kansanelake,tyoelake,unemp_after_ra)
        else:
            print('error 14, action {} age {}'.format(action,age))

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_parttime(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa osa-aikatyö (0)
        '''

        time_in_state += self.timestep
        karenssia_jaljella=0

        # irtisanominen
        if sattuma[1]<self.pinkslip_intensity[g,intage]:
            if age<self.min_retirementage:
                action=1 # unemp
                pinkslip = True
            else:
                action=2 # ve
                pinkslip = True
        else:
            pinkslip = False

        if action == 3: # or (action == 4 and age<self.min_retirementage):
            if sattuma[7]>self.parttime_fullemp_prob[intage,g] and self.randomness:
                action = 0

        if action == 0: 
            employment_status = 10 # unchanged
            tyoura += self.timestep

            tyoelake=tyoelake*self.elakeindeksi
        elif action == 1: # työttömäksi
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                    used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,
                    alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
        elif action==3:
            employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,0,tyoura,pinkslip)
        elif action==2:
            if age >= self.min_retirementage:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                    self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            elif children_under3>0:
                employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage=\
                    self.move_to_kht(pension,tyoelake,old_paid_wage,age)
            else:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                    used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                    alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                    self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                        used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,bool(has_spouse),is_spouse,humancapital,karenssia_jaljella)
        elif action==4: # move to oa_work or ove_paid
            if age >= self.min_retirementage:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage=\
                    self.move_to_oa_parttime(raw_wage,pt_action,pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                if (not ove_paid) and (age >= self.min_ove_age):
                    pension,tyoelake,ove_paid = self.move_to_ove(employment_status,pension,tyoelake,ove_paid,age,unemp_after_ra)

                employment_status = 10 # unchanged
                tyoura += self.timestep

                tyoelake = tyoelake*self.elakeindeksi

                #employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                #    self.move_to_fulltime(wage,pt_action,pension,tyoelake,age,0,tyoura,pinkslip)
        elif action == 11: # tk
            employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
        else:
            print('error 12')

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_outsider(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy tilassa työvoiman ulkopuolella (11)
        '''
        karenssia_jaljella=0

        if age >= 75: #self.max_retirementage:
            employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                    unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
        #elif sattuma[5] >= self.outsider_outrate[intage,g]:
        elif until_outsider > 0.0:
            time_in_state += self.timestep
            employment_status = 11 # unchanged
            tyoelake = tyoelake * self.elakeindeksi
        else:
            until_outsider = self.comp_time_to_outsider(0,age,g,has_spouse) # state 0 is not 11
            until_student = self.comp_time_to_study(0,age,g)

            if (action in {0,1}) and self.unemp_limit_reemp:
                if sattuma[7]>self.unemp_reemp_ft_prob[intage,g] and self.randomness:
                    if sattuma[7]<self.unemp_reemp_pt_prob[intage,g] and action == 1:
                        action = 4
                    else:
                        action = 2
            elif (action in {4,5}) and self.unemp_limit_reemp:
                if sattuma[7]>self.unemp_reemp_pt_prob[intage,g] and self.randomness:
                    action = 2

            if action in (0,1): #
                if age < self.min_retirementage - 1.0:
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
                else:
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                            self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                                unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse,early=True)
            elif action == 3:
                if children_under3>0:
                    employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage = self.move_to_kht(pension,tyoelake,old_paid_wage,age)
                else:
                    if age < self.min_retirementage - 1.0: 
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                            used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                            alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                            self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                                used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
                    else:
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                            self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                                unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse,early=True)
            elif action == 2: #
                if age < self.min_retirementage - 1.0: 
                    pinkslip = True  # ei karenssia
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                        used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                        alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                        self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                            used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
                else:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                        self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse,early=True)
            elif action in (4,5): #
                if age < self.min_retirementage - 1.0:
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
                else:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                        self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse,early=True)
            elif action == 11: # tk
                if age < self.min_retirementage: #self.max_retirementage:
                    employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                        self.move_to_disab(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left,pinkslip)
                else:
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                        self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                            unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                print('error 19: ',action)

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def stay_svpaivaraha(self,raw_wage: float,paid_wage: float,pt_action: int,employment_status: int,
                        kansanelake: float,tyoelake: float,pension: float,time_in_state: float,toe: float,toekesto: float,
                        tyoura: float,used_unemp_benefit: float,pinkslip: bool,unemp_after_ra: float,old_paid_wage: float,unempwage: float,
                        unempwage_basis: float,action: int,age: float,sattuma,intage: int,g: int,alkanut_ansiosidonnainen: bool,
                        toe58: bool,ove_paid: bool,children_under3: int,children_under18: int,basis_wage: float,has_spouse: bool,is_spouse: bool,
                        until_disab: float,until_student: float,until_outsider: float,life_left: float,humancapital: float,karenssia_jaljella: float):
        '''
        Pysy sairauspäivärahalla (14)
        '''
        #  karenssia_jaljella=0

        if time_in_state<0.3:
           if sattuma[8]<self.svpaivaraha_short3m[intage,g]: #0.5:
               exit=True
           else:
               exit=False
        else:
           exit=False

        if age >= self.max_svbenefitage and age >= self.min_retirementage:
                employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                    self.move_to_disab_state(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left)
        elif time_in_state<1.0 and not exit:
            if age >= self.max_svbenefitage and action==1:
                employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                    self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                        unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
            else:
                # tähän myös siirtymä takaisin töihin?
                time_in_state += self.timestep
                employment_status = 14 # unchanged
                tyoelake = tyoelake * self.elakeindeksi
        else:
            if (not exit and sattuma[5]<self.svpaivaraha_disabilityrate[intage,g]) or action == 11:
                employment_status,pension,kansanelake,tyoelake,paid_wage,time_in_state,ove_paid,basis_wage,until_disab,life_left,pinkslip=\
                    self.move_to_disab_state(pension,old_paid_wage,age,unemp_after_ra,kansanelake,tyoelake,ove_paid,has_spouse,children_under18,is_spouse,life_left)
            else:
                until_outsider = self.comp_time_to_outsider(14,age,g,has_spouse) # state 0 is not 11
                until_student = self.comp_time_to_study(0,age,g)

                if (action in {0}) and self.unemp_limit_reemp:
                    if sattuma[7]>self.unemp_reemp_pt_prob[intage,g] and self.randomness: # here we use part-time probability to compensate for the lack of knowledge about employment status
                        action = 2
                elif (action in (1,5)) and self.unemp_limit_reemp:
                    if sattuma[7]>self.unemp_reemp_pt_prob[intage,g] and self.randomness:
                        action = 2

                if action == 0: #
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_fulltime(raw_wage,pt_action,pension,tyoelake,age,time_in_state,tyoura,pinkslip)
                elif action == 3:
                    if age >= self.min_retirementage:
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                            self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                                unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
                    elif children_under3>0:
                        employment_status,pension,tyoelake,paid_wage,time_in_state,pinkslip,basis_wage=\
                         self.move_to_kht(pension,tyoelake,old_paid_wage,age)
                    else:
                        #pinkslip = True  # ei karenssia
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                            used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                            alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                            self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                                used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
                elif action == 2: #
                    #pinkslip = True  # ei karenssia
                    employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                        used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                        alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                        self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                            used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
                elif action == 4:
                    if age >= self.min_retirementage:
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,ove_paid,basis_wage,until_student,until_outsider=\
                            self.move_to_retirement(pension,age,kansanelake,tyoelake,employment_status,
                                unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=has_spouse,is_spouse=is_spouse)
                    else:
                        #pinkslip = True # ei karenssia
                        employment_status,kansanelake,tyoelake,pension,paid_wage,time_in_state,\
                            used_unemp_benefit,pinkslip,unemp_after_ra,unempwage_basis,\
                            alkanut_ansiosidonnainen,karenssia_jaljella,ove_paid,basis_wage=\
                            self.move_to_unemp(pension,old_paid_wage,age,kansanelake,tyoelake,toe,toekesto,pinkslip,tyoura,
                                used_unemp_benefit,unemp_after_ra,unempwage,unempwage_basis,alkanut_ansiosidonnainen,toe58,ove_paid,has_spouse,is_spouse,humancapital,karenssia_jaljella)
                elif action == 1: #
                    employment_status,pension,tyoelake,paid_wage,time_in_state,tyoura,pinkslip,basis_wage=\
                        self.move_to_parttime(raw_wage,pt_action,pension,tyoelake,age,tyoura,time_in_state)
                else:
                    print('error 19: ',action)
                until_disab = self.comp_until_disab(g,age,employment_status)

        return employment_status,kansanelake,tyoelake,pension,time_in_state,\
               pinkslip,unemp_after_ra,tyoura,used_unemp_benefit,unempwage_basis,\
               alkanut_ansiosidonnainen,ove_paid,karenssia_jaljella,basis_wage,until_disab,\
               until_student,until_outsider,life_left,humancapital

    def get_benefits(self,empstate: int,pt_state: int,wage: float,kansanelake: float,tyoelake: float,main_time_in_state: float,pinkslip: bool,unempwage: float,
                        unempwage_basis: float,main_karenssia_jaljella: float,age: float,children_under3: int,children_under7: int,children_under18: int,ove_paid: bool,used_unemp_benefit: float,
                        puoliso: int,spouse_empstate: int,spouse_pt_state: int,spouse_wage: float,spouse_kansanelake: float,puoliso_tyoelake: float,
                        puoliso_pinkslip: bool,puoliso_karenssia_jaljella: float,spouse_time_in_state: float,
                        puoliso_unempwage: float,puoliso_unempwage_basis: float,puoliso_used_unemp_benefit: float,
                        main_basis_wage: float,spouse_basis_wage: float,
                        g: int,p_g: int,potential_wage: float=0,potential_spouse_wage: float=0,kassanjasen: bool=False):
        '''
        This could be handled better
        '''
        #tis=0
        pot_wage=potential_wage
        benefitbasis = 0.0
        if empstate==0:
            wage=0
            benefitbasis=unempwage_basis
        elif empstate==1:
            #wage=wage
            pot_wage=wage
            benefitbasis=0
        elif empstate==2:
            wage=0
            benefitbasis=0
        elif empstate==3:
            wage=0
            benefitbasis=0
        elif empstate==4:
            wage=0
            benefitbasis=unempwage_basis
        elif empstate==5:
            #wage=wage
            benefitbasis=main_basis_wage
        elif empstate==6:
            #wage=wage
            benefitbasis=main_basis_wage
        elif empstate==7:
            wage=0
            benefitbasis=0
        elif empstate==8:
            wage=wage #parttimewage
            pot_wage=wage
            benefitbasis=0
        elif empstate==9:
            #wage=wage
            pot_wage=wage
            benefitbasis=0
        elif empstate==10:
            #wage=wage #parttimewage
            pot_wage=wage
            benefitbasis=0
        elif empstate==11:
            wage=0
            benefitbasis=0
        elif empstate==12:
            wage=0
            benefitbasis=0
        elif empstate==13:
            wage=0
            benefitbasis=unempwage_basis
        elif empstate==14:
            #wage=wage
            benefitbasis=main_basis_wage
        elif empstate==15:
            wage=0
            benefitbasis=0
        else:
            print('unknown state',empstate)

        #spouse_time_in_state=0
        puoliso_palkka = 0.0
        spouse_benefitbasis = 0.0
        pot_spouse_wage=potential_spouse_wage
        if spouse_empstate==0:
            puoliso_palkka=0
            spouse_benefitbasis=puoliso_unempwage_basis
        elif spouse_empstate==1:
            puoliso_palkka=spouse_wage
            pot_spouse_wage=spouse_wage
            spouse_benefitbasis=0
        elif spouse_empstate==2:
            puoliso_palkka=0
            spouse_benefitbasis=0
        elif spouse_empstate==3:
            puoliso_palkka=0
            spouse_benefitbasis=0
        elif spouse_empstate==4:
            puoliso_palkka=0
            spouse_benefitbasis=puoliso_unempwage_basis
        elif spouse_empstate==5:
            puoliso_palkka=spouse_wage
            spouse_benefitbasis=spouse_basis_wage
        elif spouse_empstate==6:
            puoliso_palkka=spouse_wage
            spouse_benefitbasis=spouse_basis_wage
        elif spouse_empstate==7:
            puoliso_palkka=0
            spouse_benefitbasis=0
        elif spouse_empstate==8:
            puoliso_palkka=spouse_wage
            pot_spouse_wage=spouse_wage
            spouse_benefitbasis=0
        elif spouse_empstate==9:
            puoliso_palkka=spouse_wage
            pot_spouse_wage=spouse_wage
            spouse_benefitbasis=0
        elif spouse_empstate==10:
            puoliso_palkka=spouse_wage
            pot_spouse_wage=spouse_wage
            spouse_benefitbasis=0
            puoliso_old_wage=0
        elif spouse_empstate==11:
            puoliso_palkka=0
            spouse_benefitbasis=0
        elif spouse_empstate==12:
            puoliso_palkka=0
            spouse_benefitbasis=0
        elif spouse_empstate==13:
            puoliso_palkka=0
            spouse_benefitbasis=puoliso_unempwage_basis
        elif spouse_empstate==14:
            puoliso_palkka=spouse_wage
            spouse_benefitbasis=spouse_basis_wage
        elif spouse_empstate==15:
            puoliso_palkka=0
            spouse_benefitbasis=0
        else:
            print('unknown state',spouse_empstate)

        paid_pension=kansanelake+tyoelake
        puoliso_paid_pension=spouse_kansanelake+puoliso_tyoelake

        netto,benq,netto_omat,netto_puoliso = self.comp_benefits(wage,benefitbasis,kansanelake,tyoelake,empstate,pt_state,main_time_in_state,
                                children_under3,children_under7,children_under18,age,
                                puoliso,spouse_empstate,spouse_pt_state,puoliso_palkka,spouse_kansanelake,puoliso_tyoelake,spouse_benefitbasis,
                                spouse_time_in_state,used_unemp_benefit,puoliso_used_unemp_benefit,
                                g,p_g,potential_wage=pot_wage,potential_spouse_wage=pot_spouse_wage,
                                irtisanottu=pinkslip,karenssia_jaljella=main_karenssia_jaljella,
                                puoliso_irtisanottu=puoliso_pinkslip,puoliso_karenssia_jaljella=puoliso_karenssia_jaljella,
                                unempwage_basis=unempwage_basis,puoliso_unempwage_basis=puoliso_unempwage_basis,
                                kassanjasen=kassanjasen,unempwage=unempwage,puoliso_unempwage=puoliso_unempwage)

        return netto,benq,netto_omat,netto_puoliso

    def pension_accrual(self,age: float,wage: float,pension: float,state: int=1,ove_paid: bool=False):
        '''
        Eläkkeen karttumisrutiini
        '''
        if age>=53 and age<63:
            acc = self.acc_over_52
        else:
            acc = self.acc

        if state in {0,4}:
            acc = self.acc_unemp

            if ove_paid>0:
                acc=0

            if age<self.min_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else: # muuten ei karttumaa
                pension = pension*self.palkkakerroin
        elif state in {1,10}:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else:
                pension = pension*self.palkkakerroin
        elif state in {16}:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else:
                pension = pension*self.palkkakerroin
        elif state in {5,6}:
            acc = self.acc_family

            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*max(wage,self.accbasis_kht)
            else:
                pension = pension*self.palkkakerroin
        elif state == 7:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*self.accbasis_kht
            else:
                pension = pension*self.palkkakerroin
        elif state == 14:
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage*self.acc_sv
            else:
                pension = pension*self.palkkakerroin
        elif state in {8,9}:
            acc = self.acc # ei korotettua
            if age<self.max_retirementage:
                pension = pension*self.palkkakerroin+acc*wage
            else:
                pension = pension*self.palkkakerroin
        elif state == 13: # tm-tuki
            pension=pension*self.palkkakerroin # ei karttumaa!
        else: # 2,3,11,12,14,15 # ei karttumaa
            pension = pension*self.palkkakerroin # vastainen eläke, ei alkanut, ei karttumaa

        return pension

    def update_pension_accrual(self,pension: float,age: float,paid_wage: float,old_paid_wage: float,employment_status: int,unempwage_basis: float,ove_paid: bool,basis_wage: float):
        '''
        Päivitä eläke kertymä
        '''
        if employment_status==0:
            pension = self.pension_accrual(age,unempwage_basis,pension,state=4,ove_paid=ove_paid)
        elif employment_status==1:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==2:
            pension = pension*self.palkkakerroin
        elif employment_status==3:
            pension = pension*self.palkkakerroin
        elif employment_status==4:
            pension = self.pension_accrual(age,unempwage_basis,pension,state=4,ove_paid=ove_paid)
        elif employment_status in (5, 6):
            pension = self.pension_accrual(age, basis_wage, pension, state=employment_status)
        elif employment_status==7: 
            pension = self.pension_accrual(age,0,pension,state=7)
        elif employment_status==8:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==9:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==10:
            pension = self.pension_accrual(age,paid_wage,pension,state=employment_status)
        elif employment_status==11:
            pension = pension * self.palkkakerroin
        elif employment_status==12:
            pension = self.pension_accrual(age,0,pension,state=employment_status)
        elif employment_status==13:
            pension = self.pension_accrual(age,0,pension,state=employment_status)
        elif employment_status==14:
            pension = self.pension_accrual(age,basis_wage,pension,state=employment_status)
        
        return pension

    def update_wage_reduction_baseline(self,state: int,wage_reduction: float,pinkslip: bool,time_in_state: float,
            g: int,age: float,initial_reduction: bool=False, student_increase: bool=False):
        '''
        Pidetään kirjaa siitä, kuinka paljon palkkaa alennetaan työttämyyden keston suhteen,
        ja miten siitä palaudutaan
        '''
        if g < 3:
            min_reduction=-0.01 # This is used to calibrate the modeled wages to match the observed wages
        else: # naisilla suurempi
            min_reduction=-0.05 # This is used to calibrate the modeled wages to match the observed wages


        if initial_reduction:
            wage_reduction=max(min_reduction,1.0-(1.0-self.wage_initial_reduction)*(1.0-wage_reduction))
        if student_increase:
            wage_reduction=max(min_reduction,wage_reduction-self.salary_const_student_final)

        if state in set([1,10]): # töissä
            wage_reduction=max(0,wage_reduction-self.salary_const_up)
        if state in {8,9}: # ve+töissä, reduction ei parane enää, vaan jää eläkkeellejääntihetken tasoon
            wage_reduction=max(0,wage_reduction) #-self.salary_const_up)
        elif state==12: # opiskelee
            wage_reduction=max(0,wage_reduction-self.salary_const_student)
        elif state in set([0,4,13,11]): # työtön tai työelämän ulkopuolella
            wage_reduction=min(1.0,wage_reduction+self.salary_const_unemp)
        elif state in set([5,6]): # äitiys-, isyys- tai vanhempainvapaa
            wage_reduction=min(1.0,wage_reduction+self.salary_const_ml)
        elif state in set([3]):
            if self.update_disab_wage_reduction:
                wage_reduction=min(1.0,wage_reduction+self.salary_const_unemp)
        elif state in set([7]): # kotihoidontuki tai ve tai tk
            wage_reduction=min(1.0,wage_reduction+self.salary_const_khh)
        elif state in set([2]): # kotihoidontuki tai ve tai tk
            wage_reduction=min(1.0,wage_reduction+self.salary_const_retirement)
        elif state in {14}: # sairaspäiväraha
            wage_reduction=min(1.0,wage_reduction+self.salary_const_svpaiva[g])
        elif state in {15}: # ei muutosta
            wage_reduction=wage_reduction
        else: # ylivuoto, ei tiloja
            wage_reduction=wage_reduction

        return wage_reduction

    def step_wage_reduction_sigma(self,min_reduction: float,change: float,wr: float) -> float:
        '''
        Docstring for step_wage_reduction_sigma

        :param self: Description
        :param min_reduction: minimum value for reduction
        :param const: how reduction changes, if positive
        :param wr: Description
        :type wr: float
        :return: Description
        :rtype: float
        '''
        #print(f'c {change}')
        if change<0: # higher reduction
            return min(self.max_reduction_sigma,max(min_reduction,wr-change))
        else: # lower reduction
            return max(min_reduction,wr-2*change*max(0.3,wr))

    def step_wage_reduction_baseline(self,min_reduction: float,change: float,wr: float) -> float:
        '''
        Docstring for step_wage_reduction_sigma

        :param self: Description
        :param min_reduction: minimum value for reduction
        :param const: how reduction changes, if positive
        :param wr: Description
        :type wr: float
        :return: Description
        :rtype: float
        '''

        return min(0.99,max(min_reduction,wr-change))

    def get_min_wagereduction(self,g: int):
        if g < 3:
            min_reduction=-0.01 # This is used to calibrate the modeled wages to match the observed wages
        else: # naisilla suurempi
            min_reduction=-0.05 # This is used to calibrate the modeled wages to match the observed wages

        return min_reduction

    def update_wage_reduction_sigma(self,state: int,wage_reduction: float,pinkslip: bool,time_in_state: float,
            g: int,age: float,initial_reduction: bool=False) -> float:
        '''
        Pidetään kirjaa siitä, kuinka paljon palkkaa alennetaan työttämyyden keston suhteen,
        ja miten siitä palaudutaan

        Tämä malli ei mene koskaan alle minimitason eikä yli yhden.

        Irtisanottuja työttömiä ei reduktio koske ensimmäisenä vuonna
        '''

        #print(f'emp {state} wr {wage_reduction} before')

        min_reduction = self.get_min_wagereduction(g)

        if initial_reduction:
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.wage_initial_reduction,wage_reduction) 
            
        wr_age = self.log_get_downsalaryconst(age,g)

        if state in {1}: # töissä
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_up-wr_age,wage_reduction) 
        elif state in {10}: # osatöissä
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_up_osaaika-wr_age,wage_reduction) 
        elif state in {8,9}: # ve+töissä, reduction ei parane enää, vaan jää eläkkeellejääntihetken tasoon
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-wr_age,wage_reduction) 
        elif state==12: # opiskelee
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,self.salary_const_student-wr_age,wage_reduction) 
        elif state in {11}: # työelämän ulkopuolella
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_unemp-wr_age,wage_reduction) 
        elif state in {0,4,13}: # työtön
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_unemp-wr_age,wage_reduction) 
        elif state in {5,6}: # isyys-, äitiys- tai vanhempainvapaa
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_ml-wr_age,wage_reduction) 
        elif state in {3}:
            if self.update_disab_wage_reduction:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_retirement-wr_age,wage_reduction) 
        elif state in {7}: # kotihoidontuki
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_khh-wr_age,wage_reduction) 
        elif state in {2}: # ve
            wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_retirement-wr_age,wage_reduction) 
        elif state in {14}: # sairaspäiväraha
            if age<50:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_svpaiva[g],wage_reduction) 
            else:
                wage_reduction = self.step_wage_reduction_baseline(min_reduction,-self.salary_const_svpaiva_over50[g],wage_reduction) 
        elif state in {15}: # ei muutosta
            wage_reduction=wage_reduction
        else: # ylivuoto, ei tiloja
            wage_reduction=wage_reduction
            print('Error in sigma reduction: state {state}')

        return wage_reduction

    # def update_family(self,puoliso: int,age: float,employment_status: int,spouse_empstate: int,sattuma) -> int:
    #     '''
    #     Päivitä puolison/potentiaalisen puolison tila & palkka
    #     Päivitä avioliitto/avoliitto
    #     '''
    #     # update marital status
    #     intage=int(np.floor(age))
    #     if puoliso>0:
    #         if self.divorce_rate[intage]>sattuma[6]:
    #             puoliso=0
    #         else:
    #             puoliso=1
    #     else:
    #         if self.marriage_rate[intage]>sattuma[6]:
    #             puoliso=1
    #         else:
    #             puoliso=0

    #     if employment_status==15 or spouse_empstate==15:
    #         puoliso=0

        return puoliso

    def move_to_mort(self,age: float,children_under3: int,children_under7: int,children_under18: int,g: int,spouse_g: int,puoliso: bool,main_prefnoise: float,spouse_prefnoise: float):
        #time_in_state += self.timestep
        if not self.include_mort:
            print('mort not included but emp state 15')

        employment_status,spouse_empstate=15,15

        wage=0
        nextwage=0
        toe=0
        if self.mortstop:
            truncated = True
            terminated = True
        else:
            age=age+self.timestep
            terminated = bool(age >= self.max_age)
            truncated = False

        pension,raw_wage,nextwage,time_in_state=0,0,0,0
        tyoelake_maksussa=0
        pinkslip,toe,toekesto,alkanut_ansiosidonnainen=False,False,False,False
        tyoura,used_unemp_benefit,wage_reduction=0,0,0
        unemp_after_ra=0
        unempwage=0
        unempwage_basis=0
        children_under3=0
        children_under7=0
        children_under18=0
        toe58,ove_paid=False,False

        spouse_wage,spouse_pension=0,0
        spouse_wage_reduction=0
        spouse_tyoelake_maksussa=0
        puoliso_next_wage=0
        puoliso_used_unemp_benefit=0
        puoliso_unemp_benefit_left=0
        puoliso_unemp_after_ra=0
        puoliso_unempwage=0
        puoliso_unempwage_basis=0
        puoliso_toe58,puoliso_alkanut_ansiosidonnainen,puoliso_pinkslip,puoliso_ove_paid = False,False,False,False
        puoliso_toe,puoliso_toekesto=0,0
        puoliso_tyoura=0
        spouse_time_in_state=0
        kansanelake=0
        spouse_kansanelake=0
        main_wage_basis=0
        spouse_wage_basis=0
        main_paid_wage=0
        spouse_paid_wage=0
        main_life_left=0
        spouse_life_left=0
        main_until_disab=0
        spouse_until_disab=0
        time_to_marriage=0
        time_to_divorce=0
        until_child=0
        main_until_student=0
        spouse_until_student=0
        main_until_outsider=0
        spouse_until_outsider=0
        main_karenssia_jaljella=0
        spouse_karenssia_jaljella=0
        jasenyys=False
        main_humancapital,spouse_humancapital=0,0

        self.pt_actions = (0,0)
        self.state = self.states.state_encode(employment_status,g,spouse_g,pension,raw_wage,age,
                        time_in_state,tyoelake_maksussa,pinkslip,toe,toekesto,tyoura,nextwage,
                        used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,
                        children_under3,children_under7,children_under18,
                        0,alkanut_ansiosidonnainen,toe58,ove_paid,jasenyys,
                        puoliso,spouse_empstate,spouse_wage,spouse_pension,
                        spouse_wage_reduction,spouse_tyoelake_maksussa,puoliso_next_wage,
                        puoliso_used_unemp_benefit,puoliso_unemp_benefit_left,
                        puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,
                        puoliso_alkanut_ansiosidonnainen,puoliso_toe58,
                        puoliso_toe,puoliso_toekesto,puoliso_tyoura,spouse_time_in_state,puoliso_pinkslip,puoliso_ove_paid,
                        kansanelake,spouse_kansanelake,
                        main_paid_wage,spouse_paid_wage,
                        main_wage_basis,spouse_wage_basis,
                        main_life_left,spouse_life_left,
                        main_until_disab,spouse_until_disab,
                        time_to_marriage,time_to_divorce,until_child,main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider,
                        main_karenssia_jaljella,spouse_karenssia_jaljella,
                        main_humancapital,spouse_humancapital,
                        main_prefnoise,spouse_prefnoise)

        if self.plotdebug:
            self.render()

        netto,benq,netto_omat,netto_puoliso = self.get_benefits(15,0,0,0,0,0,False,0,
                        0,0,0,children_under3,children_under7,children_under18,False,0,
                        0,15,0,0,0,0,
                        False,0,0,0,0,0,
                        0,0,0,3,potential_wage=0,potential_spouse_wage=0)

        benq['omat_eq'] = 0
        benq['puoliso_eq'] = 0
        benq['eq'] = 0

        reward=0
        equivalent=0
        benq['head_mask'] = self.make_head_mask(False,False,False,False) # molemmat kuolleet
        benq['omat_pt_act'],benq['puoliso_pt_act'] = self.pt_actions
        return np.array(self.state,dtype=np.float32), reward, terminated, truncated, benq

    def get_paid_wage(self,raw_wage: float,empstate: int,pt_act: int,old_wage: float=0,time_in_state: float=0):
        if empstate in {14,5,6} and time_in_state<0.25:
            paid_wage = old_wage
            main_pt_factor = 0 #self.parttime_actions[empstate,pt_act]
            pot_main_wage = paid_wage
        elif empstate in {12}:
            main_pt_factor = 0 # self.parttime_actions[empstate,pt_act]
            paid_wage = 0 #main_pt_factor*raw_wage
            pot_main_wage = paid_wage
        elif empstate in {1,10,8,9}:
            main_pt_factor = self.parttime_actions[empstate,pt_act]
            paid_wage = main_pt_factor*raw_wage
            pot_main_wage = paid_wage
        else:
            main_pt_factor = 0 # self.parttime_actions[empstate,pt_act]
            paid_wage = main_pt_factor*raw_wage
            pot_main_wage = raw_wage

        return paid_wage,main_pt_factor,pot_main_wage

    def check_empwages(self,main_empstate: int,main_wage: float,spouse_empstate: int,spouse_wage: float):
        if main_empstate not in set([3,15]) and main_wage<1.0:
            print(f'main: emp {main_empstate} w {main_wage}')
            self.render()

        if spouse_empstate not in set([3,15]) and spouse_wage<1.0:
            print(f'spouse: emp {spouse_empstate} w {spouse_wage}')
            self.render()

#############################
#
# STEP
#
#############################


    def step(self, action: int, dynprog: bool=False, debug: bool=False):
        '''
        Open AI interfacen mukainen step-funktio, joka tekee askeleen eteenpäin
        toiminnon action mukaan

        Keskeinen funktio simuloinnissa
        '''
        assert self.action_space.contains(action), "%r (%s) invalid"%(action, type(action))

        emp_action,emp_savaction,main_pt_action,spou_action,spou_savaction,spou_pt_action = self.get_actions(action)

        if self.plotdebug and False:
            print(f'act {emp_action} s_act {spou_action}')

        # main_old_paid_wage on vanha raakapalkka URGH!
        main_empstate,main_g,spou_g,main_pension,main_old_wage,age,main_tis,main_tyoelake_maksussa,main_pinkslip,main_toe,\
            main_toekesto,main_tyoura,main_used_unemp_benefit,main_wage_reduction,main_unemp_after_ra,main_unempwage,\
            main_unempwage_basis,main_prefnoise,spou_prefnoise,children_under3,children_under7,children_under18,\
            _,main_alkanut_ansiosidonnainen,main_toe58,main_ove_paid,jasen,\
            puoliso,spou_empstate,spou_old_wage,spou_pension,spou_wage_reduction,\
            spou_tyoelake_maksussa,spou_next_wage,spou_used_unemp_benefit,\
            _,spou_unemp_after_ra,spou_unempwage,\
            spou_unempwage_basis,spou_alkanut_ansiosidonnainen,spou_toe58,\
            spou_toe,spou_toekesto,spou_tyoura,spou_tis,spou_pinkslip,\
            spou_ove_paid,main_kansanelake,spou_kansanelake,main_paid_pension,\
            spou_paid_pension,main_next_wage,\
            main_old_paid_wage,spou_old_paid_wage,\
            main_basis_wage,spou_basis_wage,\
            main_life_left,spou_life_left,main_until_disab,spou_until_disab,\
            time_to_marriage,time_to_divorce,until_birth,\
            main_until_student,spou_until_student,main_until_outsider,spou_until_outsider,\
            main_karenssia_jaljella,spou_karenssia_jaljella,main_humancapital,spou_humancapital\
                 = self.states.state_decode(self.state)

        main_wage = main_next_wage
        spou_wage = spou_next_wage
        main_old_empstate = main_empstate
        spou_old_empstate = spou_empstate

        self.check_empwages(main_empstate,main_wage,spou_empstate,spou_wage)
        main_paid_wage,main_pt_factor,pot_main_wage = self.get_paid_wage(main_wage,main_empstate,main_pt_action,main_old_paid_wage,main_tis)
        spou_paid_wage,spou_pt_factor,pot_spou_wage = self.get_paid_wage(spou_wage,spou_empstate,spou_pt_action,spou_old_paid_wage,spou_tis)

        #print(f'main_old_wage {main_old_wage} main_old_paid_wage {main_old_paid_wage} main paid wage {main_paid_wage} ')
        #print(f'spou_old_wage {spou_old_wage} spou_old_paid_wage {spou_old_paid_wage} spou paid wage {spou_paid_wage} ')

        intage=int(math.floor(age))
        t=round((age-self.min_age)/self.timestep)
        main_moved=False
        spou_moved=False
        main_action_forced=False # pakotettu siirtymä ohittaa agentin valinnan
        spou_action_forced=False

        if self.randomness: # can be disabled for testing purposes
            # kaikki satunnaisuus kerralla
            sattuma = self.np_random.uniform(size=9)
            sattuma2 = self.np_random.uniform(size=9)

            if self.include_spouses:
                #puoliso = self.update_family(puoliso,age,main_empstate,spou_empstate,sattuma)
                if main_empstate not in {15} and spou_empstate not in {15}:
                    if puoliso:
                        if time_to_divorce <= 0:
                            puoliso = False
                            time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,main_g,spou_g)
                        else:
                            time_to_divorce -= self.timestep
                    else:
                        if time_to_marriage <= 0:
                            puoliso = True
                            time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,main_g,spou_g)
                        else:
                            time_to_marriage -= self.timestep
            else:
                puoliso=False

            if until_birth <= 0.0: # vanhempainvapaa
                # ikä valittu äidin iän mukaan. oikeastaan tämä ei mene ihan oikein miehille
                if spou_empstate not in {3,15}: # äiti ei ole tiloissa 3 tai 15
                    until_birth = self.comp_until_birth(spou_g,age,children_under18,initial=False)
                    self.infostate_add_child(age)
                    spou_empstate,spou_pension,spou_tyoelake_maksussa,spou_paid_wage,spou_tis,spou_pinkslip,spou_basis_wage=\
                        self.move_to_motherleave(spou_pension,spou_tyoelake_maksussa,age,True,spou_old_paid_wage)
                    #spou_karenssia_jaljella = 0
                    spou_wage_reduction = self.update_wage_reduction(spou_empstate,spou_wage_reduction,spou_pinkslip,spou_tis,spou_g,age)
                    spou_moved = True
                    if sattuma[4]<0.90 and main_empstate not in set([3,15]):
                        main_empstate,main_pension,main_tyoelake_maksussa,main_paid_wage,main_tis,main_pinkslip,main_basis_wage=\
                            self.move_to_fatherleave(main_pension,main_tyoelake_maksussa,age,False,main_old_paid_wage)
                        #main_karenssia_jaljella=0
                        main_wage_reduction = self.update_wage_reduction(main_empstate,main_wage_reduction,main_pinkslip,main_tis,main_g,age)
                        main_moved = True
            # siirtymät
            if main_empstate!=15 and not main_moved:
                if main_life_left <= 0 and self.include_mort:
                    if puoliso: # avo- tai avioliitossa
                        # huomioi vain maksussa olevan puolison eläkkeen. Ei taida olla oikein.
                        spou_tyoelake_maksussa = self.comp_familypension(puoliso,main_empstate,spou_empstate,
                            main_tyoelake_maksussa,main_pension,age,spou_tyoelake_maksussa,
                            spou_pension,children_under18,False)
                    main_empstate,main_pension,main_wage,main_tis,puoliso,main_tyoelake_maksussa,main_kansanelake,main_basis_wage,main_humancapital=\
                        self.move_to_deceiced()
                    main_moved = True
                elif main_until_disab <= 0 and main_empstate not in {3,14,15}:
                    emp_action=11 # disability
                    main_action_forced=True
                elif main_until_student <= 0.0 and main_empstate in {0,1,4,10,13} and age<self.min_retirementage and not main_moved: # opiskelu sisään, not in set([2,3,5,6,7,8,9,11,12,15]):
                    main_empstate,main_paid_wage,main_pension,main_tyoelake_maksussa,main_tis,main_pinkslip,main_basis_wage,main_until_student,main_karenssia_jaljella,main_pt_factor=\
                        self.move_to_student(main_wage,main_pt_action,main_pension,main_tyoelake_maksussa,age,main_tis,main_tyoura,main_pinkslip,main_g,main_karenssia_jaljella)
                    main_wage_reduction = self.update_wage_reduction(main_empstate,main_wage_reduction,main_pinkslip,main_tis,main_g,age)
                    main_moved = True
                elif main_until_outsider <= 0.0 and main_empstate in {0,1,4,10,12,13} and age<self.max_retirementage and not main_moved: # not in set([2,3,5,6,7,8,9,11,15]), outsider sisään
                    main_empstate,main_pension,main_tyoelake_maksussa,main_paid_wage,main_tis,main_pinkslip,main_basis_wage,main_until_outsider,main_karenssia_jaljella=\
                        self.move_to_outsider(main_pension,main_tyoelake_maksussa,age,main_g,puoliso,moved=main_moved)
                    main_wage_reduction = self.update_wage_reduction(main_empstate,main_wage_reduction,main_pinkslip,main_tis,main_g,age)
                    main_moved = True

            if spou_empstate!=15 and not spou_moved:
                if spou_life_left <= 0 and spou_empstate!=15 and self.include_mort:
                    if puoliso: # avo- tai avioliitossa
                        # huomioi vain maksussa olevan puolison eläkkeen. Ei taida olla oikein.
                        main_tyoelake_maksussa = self.comp_familypension(puoliso,spou_empstate,main_empstate,
                            spou_tyoelake_maksussa,spou_pension,age,main_tyoelake_maksussa,
                            main_pension,children_under18,True)
                    spou_empstate,spou_pension,spou_wage,spou_tis,puoliso,spou_tyoelake_maksussa,spou_kansanelake,spou_basis_wage,spou_humancapital=\
                        self.move_to_deceiced()
                    spou_moved = True
                elif spou_until_disab <= 0 and spou_empstate not in {3,14,15}:
                    spou_action=11 # disability
                    spou_action_forced=True
                elif spou_until_student <= 0.0 and spou_empstate in {0,1,4,10,13} and age<self.min_retirementage and not spou_moved: # opiskelu sisään, not in set([2,3,5,6,7,8,9,11,12,15]):
                    spou_empstate,spou_paid_wage,spou_pension,spou_tyoelake_maksussa,spou_tis,spou_pinkslip,spou_basis_wage,spou_until_student,spou_karenssia_jaljella,spou_pt_factor=\
                        self.move_to_student(spou_wage,spou_pt_action,spou_pension,spou_tyoelake_maksussa,age,spou_tis,spou_tyoura,spou_pinkslip,spou_g,spou_karenssia_jaljella)
                    spou_wage_reduction = self.update_wage_reduction(spou_empstate,spou_wage_reduction,spou_pinkslip,spou_tis,spou_g,age)
                    spou_moved = True
                elif spou_until_outsider <= 0.0 and spou_empstate in {0,1,4,10,12,13} and age<self.max_retirementage and not spou_moved: # outsider sisään, not in set([2,3,5,6,7,8,9,11,12,15]):
                    spou_empstate,spou_pension,spou_tyoelake_maksussa,spou_paid_wage,spou_tis,spou_pinkslip,spou_basis_wage,spou_until_outsider,spou_karenssia_jaljella=\
                        self.move_to_outsider(spou_pension,spou_tyoelake_maksussa,age,spou_g,puoliso,moved=spou_moved)
                    spou_wage_reduction = self.update_wage_reduction(spou_empstate,spou_wage_reduction,spou_pinkslip,spou_tis,spou_g,age)
                    spou_moved = True
        else:
            # tn ei ole koskaan alle rajan, jos tämä on 1
            sattuma = np.ones(9)
            sattuma2 = np.ones(9)

        if main_empstate==15 and spou_empstate==15: # both deceiced
            return self.move_to_mort(age,children_under3,children_under7,children_under18,main_g,spou_g,puoliso,main_prefnoise,spou_prefnoise)

        #karenssia_jaljella,spou_karenssia_jaljella=0,0 # karenssi max 3m
        if age >= self.max_retirementage and main_empstate not in set([2,3,15]):
            if sattuma[2]<0.8:
                main_empstate,main_kansanelake,main_tyoelake_maksussa,main_pension,main_paid_wage,main_tis,main_ove_paid,main_basis_wage,main_until_student,main_until_outsider\
                    = self.move_to_retirement(main_pension,age,main_kansanelake,main_tyoelake_maksussa,
                        main_empstate,main_unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=bool(puoliso),is_spouse=False)
                main_pinkslip = False
                main_wage_reduction = self.update_wage_reduction(main_empstate,main_wage_reduction,main_pinkslip,main_tis,main_g,age)
                main_karenssia_jaljella=0
                main_moved = True

        if age >= self.max_retirementage and spou_empstate not in set([2,3,15]):
            if sattuma2[2]<0.8:
                spou_empstate,spou_kansanelake,spou_tyoelake_maksussa,spou_pension,spou_paid_wage,spou_tis,spou_ove_paid,spou_basis_wage,spou_until_student,spou_until_outsider\
                    = self.move_to_retirement(spou_pension,age,spou_kansanelake,spou_tyoelake_maksussa,spou_empstate,\
                        spou_unemp_after_ra,all_acc=True,scale_acc=True,has_spouse=bool(puoliso),is_spouse=True)
                spou_pinkslip = False
                spou_wage_reduction = self.update_wage_reduction(spou_empstate,spou_wage_reduction,spou_pinkslip,spou_tis,spou_g,age)
                spou_karenssia_jaljella=0
                spou_moved = True

        main_action_used = (not main_moved) and main_empstate != 15 and not main_action_forced
        if (not main_moved) and main_empstate != 15:
            # hoidetaan tilasiirtymät ja -pysymiset alirutiineilla, joita kutsutaan mäppäämällä tila funktioksi,
            # jota sitten kutsutaan
            is_spou=False
            emp_action = TrackedAction(emp_action)
            main_empstate,main_kansanelake,main_tyoelake_maksussa,main_pension,main_tis,main_pinkslip,\
            main_unemp_after_ra,main_tyoura,main_used_unemp_benefit,main_unempwage_basis,main_alkanut_ansiosidonnainen,main_ove_paid,main_karenssia_jaljella,\
            main_basis_wage,main_until_disab,main_until_student,main_until_outsider,main_life_left,main_humancapital\
                = self.map_stays[main_empstate](main_wage,main_paid_wage,main_pt_action,main_empstate,main_kansanelake,main_tyoelake_maksussa,
                                main_pension,main_tis,main_toe,main_toekesto,main_tyoura,main_used_unemp_benefit,main_pinkslip,main_unemp_after_ra,
                                main_old_paid_wage,main_unempwage,main_unempwage_basis,emp_action,age,sattuma,intage,main_g,main_alkanut_ansiosidonnainen,
                                main_toe58,main_ove_paid,children_under3,children_under18,main_basis_wage,puoliso,is_spou,\
                                main_until_disab,main_until_student,main_until_outsider,main_life_left,main_humancapital,main_karenssia_jaljella)
            main_wage_reduction = self.update_wage_reduction(main_empstate,main_wage_reduction,main_pinkslip,main_tis,main_g,age)
            main_action_used = main_action_used and emp_action.read

        spou_action_used = (not spou_moved) and spou_empstate != 15 and not spou_action_forced
        if (not spou_moved) and spou_empstate != 15:
            # hoidetaan tilasiirtymät ja -pysymiset alirutiineilla, joita kutsutaan mäppäämällä tila funktioksi,
            # jota sitten kutsutaan
            is_spou=True
            spou_action = TrackedAction(spou_action)
            spou_empstate,spou_kansanelake,spou_tyoelake_maksussa,spou_pension,spou_tis,spou_pinkslip,\
            spou_unemp_after_ra,spou_tyoura,spou_used_unemp_benefit,spou_unempwage_basis,spou_alkanut_ansiosidonnainen,spou_ove_paid,\
            spou_karenssia_jaljella,spou_basis_wage,spou_until_disab,spou_until_student,spou_until_outsider,spou_life_left,spou_humancapital\
                = self.map_stays[spou_empstate](spou_wage,spou_paid_wage,spou_pt_action,spou_empstate,spou_kansanelake,spou_tyoelake_maksussa,spou_pension,spou_tis,spou_toe,spou_toekesto,
                               spou_tyoura,spou_used_unemp_benefit,spou_pinkslip,spou_unemp_after_ra,spou_old_paid_wage,spou_unempwage,spou_unempwage_basis,
                               spou_action,age,sattuma2,intage,spou_g,spou_alkanut_ansiosidonnainen,spou_toe58,spou_ove_paid,children_under3,children_under18,spou_basis_wage,
                               puoliso,is_spou,spou_until_disab,spou_until_student,spou_until_outsider,spou_life_left,spou_humancapital,spou_karenssia_jaljella )
            spou_wage_reduction = self.update_wage_reduction(spou_empstate,spou_wage_reduction,spou_pinkslip,spou_tis,spou_g,age)
            spou_action_used = spou_action_used and spou_action.read

        # siirtymäaskeleella oletustunnit, ks. hours_carried_over
        main_hours_used = self.hours_carried_over(main_old_empstate,main_empstate)
        spou_hours_used = self.hours_carried_over(spou_old_empstate,spou_empstate)
        if main_empstate in {1,8,9,10} and not main_hours_used:
            main_pt_action = self.default_pt_action
        if spou_empstate in {1,8,9,10} and not spou_hours_used:
            spou_pt_action = self.default_pt_action

        main_paid_wage,main_pt_factor,pot_main_wage = self.get_paid_wage(main_wage,main_empstate,main_pt_action,main_old_paid_wage,main_tis-0.25)
        spou_paid_wage,spou_pt_factor,pot_spou_wage = self.get_paid_wage(spou_wage,spou_empstate,spou_pt_action,spou_old_paid_wage,spou_tis-0.25)

        #print(f'main_old_wage {main_old_wage} main_old_paid_wage {main_old_paid_wage} main paid wage {main_paid_wage} ')
        #print(f'spou_old_wage {spou_old_wage} spou_old_paid_wage {spou_old_paid_wage} spou paid wage {spou_paid_wage} ')

        main_pension = self.update_pension_accrual(main_pension,age,main_paid_wage,main_old_paid_wage,main_empstate,main_unempwage_basis,main_ove_paid,main_basis_wage)
        spou_pension = self.update_pension_accrual(spou_pension,age,spou_paid_wage,spou_old_paid_wage,spou_empstate,spou_unempwage_basis,spou_ove_paid,spou_basis_wage)

        netto,benq,netto_main,netto_spou = self.get_benefits(main_empstate,main_pt_action,main_paid_wage,main_kansanelake,main_tyoelake_maksussa,
                    main_tis,main_pinkslip,main_unempwage,main_unempwage_basis,main_karenssia_jaljella,age,
                    children_under3,children_under7,children_under18,main_ove_paid,main_used_unemp_benefit,
                    puoliso,spou_empstate,spou_pt_action,spou_paid_wage,spou_kansanelake,spou_tyoelake_maksussa,
                    spou_pinkslip,spou_karenssia_jaljella,spou_tis,spou_unempwage,spou_unempwage_basis,
                    spou_used_unemp_benefit,main_basis_wage,spou_basis_wage,
                    main_g,spou_g,potential_wage=pot_main_wage,potential_spouse_wage=pot_spou_wage,kassanjasen=jasen)

        # after this, we prepare for the next step
        old_age = age # utility computation
        age = age + self.timestep
        terminated = bool(age >= self.max_age)
        truncated = False
        done = terminated or truncated

        # UPDATE parameters
        until_birth,main_life_left,spou_life_left,main_until_disab,spou_until_disab,main_until_student,spou_until_student,main_until_outsider,spou_until_outsider = \
            self.update_times(age,main_empstate,spou_empstate,until_birth,main_life_left,spou_life_left,main_until_disab,spou_until_disab,
                main_until_student,spou_until_student,main_until_outsider,spou_until_outsider)

        # UPDATE työssäoloehto (toe)
        main_used_unemp_benefit,main_alkanut_ansiosidonnainen,main_unempwage_basis,main_pvr_jaljella,\
         main_toe,main_toekesto,main_toe58,main_unempwage,children_under3,children_under7,children_under18,jasen = \
            self.update_toes(t,age,main_tyoura,main_empstate,main_paid_wage,main_basis_wage,main_unempwage_basis,False,
                    main_used_unemp_benefit,main_alkanut_ansiosidonnainen,main_unempwage)

        spou_used_unemp_benefit,spou_alkanut_ansiosidonnainen,spou_unempwage_basis,spou_pvr_jaljella,\
         spou_toe,spou_toekesto,spou_toe58,spou_unempwage,_,_,_,jasen = \
            self.update_toes(t,age,spou_tyoura,spou_empstate,spou_paid_wage,spou_basis_wage,spou_unempwage_basis,True,
                    spou_used_unemp_benefit,spou_alkanut_ansiosidonnainen,spou_unempwage)

        # compute utilities
        if not done:
            reward_main,main_equivalent = self.log_utility(netto_main,main_empstate,old_age,g=main_g,pinkslip=main_pinkslip,prefnoise=main_prefnoise,pt_factor=main_pt_factor,
                                                           children_under_3y=children_under3,children_under_7y=children_under7,spouse=puoliso,spouse_empstate=spou_empstate)
            reward_spou,spou_equivalent = self.log_utility(netto_spou,spou_empstate,old_age,g=spou_g,pinkslip=spou_pinkslip,prefnoise=spou_prefnoise,pt_factor=spou_pt_factor,
                                                           children_under_3y=children_under3,children_under_7y=children_under7,spouse=puoliso,spouse_empstate=main_empstate)
            reward=reward_main+reward_spou
            equivalent=main_equivalent+spou_equivalent
            
            if not np.isfinite(reward_main):
                print('omat',netto_main,reward_main)
            if not np.isfinite(reward_spou):
                print('puoliso',netto_spou,reward_spou)

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent
            benq['omat_dis_wage5y'] = self.main_dis_wage5y
            benq['puoliso_dis_wage5y'] = self.spouse_dis_wage5y
            benq['eq'] = equivalent
        elif self.steps_beyond_done is None:
            self.steps_beyond_done = 0

            main_tyoelake_maksussa += self.elinaikakerroin*main_pension # ei ihan oikein! lykkäyskorotus puuttuu, optimoijan pitäisi huomata, joten ei vaikutusta?
            main_pension=0.0
            spou_tyoelake_maksussa += self.elinaikakerroin*spou_pension # ei ihan oikein! lykkäyskorotus puuttuu, optimoijan pitäisi huomata, joten ei vaikutusta?
            spou_pension=0.0

            netto,benq,netto_main,netto_spou = self.get_benefits(main_empstate,main_pt_action,main_paid_wage,main_kansanelake,main_tyoelake_maksussa,main_tis,main_pinkslip,
                main_unempwage,main_unempwage_basis,main_karenssia_jaljella,age,children_under3,children_under7,children_under18,main_ove_paid,main_used_unemp_benefit,
                puoliso,spou_empstate,spou_pt_action,spou_paid_wage,spou_kansanelake,spou_tyoelake_maksussa,spou_pinkslip,spou_karenssia_jaljella,
                spou_tis,spou_unempwage,spou_unempwage_basis,spou_used_unemp_benefit,0,0,main_g,spou_g,potential_wage=pot_main_wage,potential_spouse_wage=pot_spou_wage)

            if main_empstate in {2,3,8,9}: # retired
                reward_main,main_equivalent = self.log_utility(netto_main,main_empstate,old_age,g=main_g,pinkslip=main_pinkslip,prefnoise=main_prefnoise,
                                                               children_under_3y=children_under3,spouse_empstate=spou_empstate)
                k=round(main_life_left/self.timestep)
                reward_main *= self.npv_gpension[k] # discounting with pension index & gamma
                npv0 = k
                npv = self.npv_pension[k]
            else:
                # giving up the pension
                reward_main,main_equivalent = 0.0,0.0
                npv,npv0 = 0.0,0.0

            if spou_empstate in {2,3,8,9}: # retired
                reward_spou,spou_equivalent = self.log_utility(netto_spou,spou_empstate,old_age,g=spou_g,pinkslip=spou_pinkslip,prefnoise=spou_prefnoise,
                                                               children_under_3y=children_under3,spouse_empstate=main_empstate)
                k=round(spou_life_left/self.timestep)
                reward_spou *= self.npv_gpension[k] # discounting with pension index & gamma
                p_npv0 = k
                p_npv = self.npv_pension[k]
            else:
                # giving up the pension
                reward_spou,spou_equivalent = 0.0,0.0
                p_npv,p_npv0=0.0,0.0

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent

            # updates benq directly
            self.scale_q(npv,npv0,p_npv,p_npv0,benq,age)

            # total reward is
            reward=reward_main+reward_spou
            equivalent=main_equivalent+spou_equivalent
            benq['eq'] = equivalent
            benq['omat_dis_wage5y'] = self.main_dis_wage5y
            benq['puoliso_dis_wage5y'] = self.spouse_dis_wage5y
            main_pinkslip = False
        else:
            if self.steps_beyond_done == 0:
                logger.warn("You are calling 'step()' even though this environment has already returned done = True. You should always call 'reset()' once you receive 'done = True' -- any further steps are undefined behavior.")
            self.steps_beyond_done += 1
            reward = 0.0
            equivalent = 0.0
            main_equivalent = 0.0
            spou_equivalent = 0.0

            benq['omat_eq'] = main_equivalent
            benq['puoliso_eq'] = spou_equivalent
            benq['omat_dis_wage5y'] = 0
            benq['puoliso_dis_wage5y'] = 0
            benq['eq'] = equivalent

        # työllisyyspreferenssin AR(1)-päivitys palkkion jälkeen, kerran neljänneksessä
        if main_empstate != 15:
            main_prefnoise = self.update_prefnoise(main_prefnoise,main_g)
        if spou_empstate != 15:
            spou_prefnoise = self.update_prefnoise(spou_prefnoise,spou_g)

        # seuraava palkka tiedoksi valuaatioapproksimaattorille
        if main_empstate in {15}:
            main_next_wage=0
        else:
            main_next_wage = self.get_wage(age,main_wage_reduction)

        if spou_empstate in {15}:
            spou_next_wage=0
        else:
            spou_next_wage = self.get_spousewage(age,spou_wage_reduction)

        self.pt_actions = (main_pt_action,spou_pt_action)
        self.state = self.states.state_encode(main_empstate,main_g,spou_g,main_pension,main_wage,age,main_tis,
                                main_tyoelake_maksussa,main_pinkslip,main_toe,main_toekesto,main_tyoura,main_next_wage,main_used_unemp_benefit,
                                main_wage_reduction,main_unemp_after_ra,main_unempwage,main_unempwage_basis,
                                children_under3,children_under7,children_under18,
                                main_pvr_jaljella,main_alkanut_ansiosidonnainen,main_toe58,main_ove_paid,jasen,
                                puoliso,spou_empstate,spou_wage,spou_pension,
                                spou_wage_reduction,spou_tyoelake_maksussa,spou_next_wage,
                                spou_used_unemp_benefit,spou_pvr_jaljella,
                                spou_unemp_after_ra,spou_unempwage,spou_unempwage_basis,
                                spou_alkanut_ansiosidonnainen,spou_toe58,
                                spou_toe,spou_toekesto,spou_tyoura,spou_tis,
                                spou_pinkslip,spou_ove_paid,
                                main_kansanelake,spou_kansanelake,
                                main_paid_wage,spou_paid_wage,
                                main_basis_wage,spou_basis_wage,
                                main_life_left,spou_life_left,
                                main_until_disab,spou_until_disab,
                                time_to_marriage,time_to_divorce,until_birth,
                                main_until_student,spou_until_student,main_until_outsider,spou_until_outsider,
                                main_karenssia_jaljella,spou_karenssia_jaljella,main_humancapital,spou_humancapital,
                                main_prefnoise,spou_prefnoise)

        #print(self.states.print_state(self.state,decode=False))

        #self.check_cstate()
        if self.plotdebug:
            self.render(done=done,reward=reward,netto=netto,benq=benq,netto_omat=netto_main,netto_puoliso=netto_spou)

        #if terminated or truncated: 
        #    print(f'age {age:.2f} empstate {main_empstate} truncated {truncated} terminated {terminated}')

        rew = np.float32(reward)

        # mitkä toimintopäät vaikuttivat tähän askeleeseen (ACKTR head_mask_key='head_mask')
        # maski koskee tilaa, jossa toiminto valittiin, eli askeleen alun tilaa
        main_free = main_old_empstate in self.head_mask_free_states
        spou_free = spou_old_empstate in self.head_mask_free_states
        benq['head_mask'] = self.make_head_mask(main_action_used or main_free,spou_action_used or spou_free,
                                                main_hours_used or main_free,spou_hours_used or spou_free)
        # tuntivalinta ei ole tilassa, joten tilastot lukevat sen infosta
        benq['omat_pt_act'],benq['puoliso_pt_act'] = self.pt_actions
        return np.array(self.state,dtype=np.float32), reward, terminated, truncated, benq

    def update_toes(self,t: float,age: float,tyoura: float,empstate: int,main_paid_wage: float,main_basis_wage: float,unempwage_basis: float,is_spouse: bool,
                    used_unemp_benefit: float,alkanut_ansiosidonnainen: bool,unempwage_old: float):
        toe58 = self.check_toe58(age,tyoura,is_spouse=is_spouse)
        work={1,10}
        retired={2,8,9}
        self.infostate_kassanjasenyys_update(age,empstate)
        self.update_infostate(t,empstate,main_paid_wage,main_basis_wage,unempwage_basis,is_spouse=is_spouse)

        toe,toekesto,unempwage,children_under3,children_under7,children_under18 = self.comp_infostats(age,is_spouse=is_spouse)
        if age >= 58 and self.suojasaanto_toe58: # suojasääntö
            unempwage = max(unempwage,unempwage_old)

        if empstate in work and self.tyossaoloehto(toe,tyoura,age):
            used_unemp_benefit=0
            alkanut_ansiosidonnainen=False
            #if alkanut_ansiosidonnainen>0:
            #    if not self.infostate_check_aareset(age):
            #        alkanut_ansiosidonnainen=0
        elif empstate in retired:
            alkanut_ansiosidonnainen=False
        #if (not alkanut_ansiosidonnainen) or age>self.max_unemploymentbenefitage:
        #    unempwage_basis=0

        if empstate not in set([2,3,8,9,15]) and age<self.max_unemploymentbenefitage:
            if self.porrasta_toe and (empstate in set([0,4]) or alkanut_ansiosidonnainen):
                old_toe = self.comp_oldtoe(is_spouse=is_spouse)
                pvr_jaljella = self.comp_unempdays_left(used_unemp_benefit,tyoura,age,toe,empstate,alkanut_ansiosidonnainen,toe58,old_toe,printti=False)
            else:
                pvr_jaljella = self.comp_unempdays_left(used_unemp_benefit,tyoura,age,toe,empstate,alkanut_ansiosidonnainen,toe58,toekesto)
        else:
            pvr_jaljella=0

        jasen = self.get_kassanjasenyys()

        return used_unemp_benefit,alkanut_ansiosidonnainen,unempwage_basis,pvr_jaljella,toe,toekesto,toe58,unempwage,\
               children_under3,children_under7,children_under18,jasen

    def update_times(self,age,main_empstate,spouse_empstate,until_birth,main_life_left,spouse_life_left,main_until_disab,spouse_until_disab,
                     main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider):

        if age<=55 and spouse_empstate not in {3,15}:
            until_birth -= self.timestep

        if main_empstate != 15:
            main_life_left -= self.timestep

        if spouse_empstate != 15:
            spouse_life_left -= self.timestep

        if main_empstate not in {3,14,15}:
            main_until_disab -= self.timestep
            main_until_student -= self.timestep
            main_until_outsider -= self.timestep

        if spouse_empstate not in {3,14,15}:
            spouse_until_disab -= self.timestep
            spouse_until_student -= self.timestep
            spouse_until_outsider -= self.timestep

        return until_birth,main_life_left,spouse_life_left,main_until_disab,spouse_until_disab,main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider

    def scale_q(self,npv: float,npv0: float,p_npv: float,p_npv0: float,benq: dict,age: float) -> None:
        '''
        Scaling the incomes etc by a discounted nominal present value
        '''
        omat='omat_'
        puoliso='puoliso_'

        v_pens={omat: npv, puoliso: p_npv}
        v0_pens={omat: npv0, puoliso: p_npv0}
        for alku in set([omat,puoliso]):
            p1=v_pens[alku]
            p2=v0_pens[alku]
            benq[alku+'verot'] *= p1
            benq[alku+'etuustulo_brutto'] *= p1
            benq[alku+'ylevero'] *= p1
            benq[alku+'alv'] *= p1
            benq[alku+'valtionvero'] *= p1
            benq[alku+'kunnallisvero'] *= p1
            benq[alku+'asumistuki'] *= p1   # eläkeläisen asumistuki puuttuu??
            benq[alku+'tyotvakmaksu'] *= p1 # tätä ei oikeastaan tarvita, mutta ei haittaa
            benq[alku+'sairausvakuutusmaksu'] *= p1 # sairaanhoitomaksu maksetaan myös eläketulosta
            benq[alku+'elake_maksussa'] *= p1
            benq[alku+'tyoelake'] *= p1 
            #benq[alku+'tyokyvyttomyyselake'] *= p1
            #benq[alku+'osittainenvanhuuselake'] *= p1
            benq[alku+'vanhuuselake'] *= p1
            benq[alku+'kansanelake'] *= p1 # p.o. kelaindeksillä
            benq[alku+'takuuelake'] *= p1 # p.o. kelaindeksillä
            benq[alku+'kokoelake'] *= p1
            benq[alku+'perustulo'] *= p1
            benq[alku+'toimeentulotuki'] *= p1
            benq[alku+'netto'] *= p1
            benq[alku+'etuustulo_netto'] *= p1
            benq[alku+'eq'] *= p1
            benq[alku+'multiplier'] = p2

        benq['verot'] = benq[omat+'verot']+benq[puoliso+'verot']
        benq['etuustulo_brutto'] = benq[omat+'etuustulo_brutto']+benq[puoliso+'etuustulo_brutto']
        benq['ylevero'] = benq[omat+'ylevero']+benq[puoliso+'ylevero']
        benq['alv'] = benq[omat+'alv']+benq[puoliso+'alv']
        benq['valtionvero'] = benq[omat+'valtionvero']+benq[puoliso+'valtionvero']
        benq['kunnallisvero'] = benq[omat+'kunnallisvero']+benq[puoliso+'kunnallisvero']
        benq['asumistuki'] = benq[omat+'asumistuki']+benq[puoliso+'asumistuki']
        benq['tyotvakmaksu'] = benq[omat+'tyotvakmaksu']+benq[puoliso+'tyotvakmaksu']
        benq['sairausvakuutusmaksu'] = benq[omat+'sairausvakuutusmaksu']+benq[puoliso+'sairausvakuutusmaksu']
        benq['elake_maksussa'] = benq[omat+'elake_maksussa']+benq[puoliso+'elake_maksussa']
        benq['tyoelake'] = benq[omat+'tyoelake']+benq[puoliso+'tyoelake']
        benq['tyokyvyttomyyselake'] = benq[omat+'tyokyvyttomyyselake']+benq[puoliso+'tyokyvyttomyyselake']
        benq['osittainenvanhuuselake'] = benq[omat+'osittainenvanhuuselake']+benq[puoliso+'osittainenvanhuuselake']
        benq['vanhuuselake'] = benq[omat+'vanhuuselake']+benq[puoliso+'vanhuuselake']
        benq['kansanelake'] = benq[omat+'kansanelake']+benq[puoliso+'kansanelake']
        benq['takuuelake'] = benq[omat+'takuuelake']+benq[puoliso+'takuuelake']
        benq['kokoelake'] = benq[omat+'kokoelake']+benq[puoliso+'kokoelake']
        #delta = benq['kokoelake'] - benq['kansanelake'] - benq['takuuelake'] - benq['tyoelake']
        benq['perustulo'] = benq[omat+'perustulo']+benq[puoliso+'perustulo']
        benq['toimeentulotuki'] = benq[omat+'toimeentulotuki']+benq[puoliso+'toimeentulotuki']
        benq['netto'] = benq[omat+'netto']+benq[puoliso+'netto']
        benq['etuustulo_netto'] = benq[omat+'etuustulo_netto']+benq[puoliso+'etuustulo_netto']
        benq['eq'] = benq[omat+'eq']+benq[puoliso+'eq']
        #benq['multiplier'] = (benq[omat+'multiplier']+benq[puoliso+'multiplier'])/2

    #  Perussetti, tuottaa korkean elastisuuden

    ##################
    ###
    ###     UTILITY
    ###
    ##################

    def log_utility_params(self):
        #
        # OVE - YES
        # MORT - YES
        # DETERMINISTIC
        #

        # scaling for economic cycle reduction for penalty terms (1.0 = no reduction)
        # 2018 sopiva
        #self.workfactor_m = 0.95
        #self.workfactor_w = 0.91

        # 2024 sopiva
        self.workfactor_m = 1.60
        self.workfactor_w = 1.40

        self.max_reduction_sigma = 0.60

        # heikentymiset
        self.salary_const_unemp = 0.020*self.timestep # työttömyydestä palkka alenee tämän verran vuodessa
        self.salary_const_khh = 0.005*self.timestep # 0.015 # työttämyydestä palkka alenee tämän verran vuodessa, taso huomioitu jo keskipalkoissa (yksilökohtaisuus jää tänne); palkkapenalty on jo mukana keskipalkoissa, joten tässä ei
        self.salary_const_ml = 0.000*self.timestep # vanhempainvapaasta palkka alenee tämän verran vuodessa; palkkapenalty on jo mukana keskipalkoissa, joten tässä ei
        self.salary_const_retirement = 0.10*self.timestep # vanhuuseläkkeellä muutos nopeampaa
        self.salary_const_svpaiva_over50 = np.array([0.30,0.25,0.20,0.30,0.25,0.20])*self.timestep # pitkällä svpäivärahalla muutos nopeaa fyysisissä töissä
        self.salary_const_svpaiva = np.array([0.225,0.225,0.20,0.225,0.225,0.20])*self.timestep # pitkällä svpäivärahalla muutos nopeaa fyysisissä töissä
        self.salary_const_down_men_30 = 0.0000*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_40 = 0.0010*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_50 = 0.0025*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_men_60 = 0.0050*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_30 = 0.000*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_40 = 0.0010*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_50 = 0.0025*self.timestep # iän mukana osaaminen heikkenee
        self.salary_const_down_women_60 = 0.0050*self.timestep # iän mukana osaaminen heikkenee

        # korotukset
        self.salary_const_up = 0.0275*self.timestep # työssäolo palauttaa ansioita tämän verran vuodessa
        self.salary_const_up_osaaika = 0.0200*self.timestep # osa-aikainen työssäolo palauttaa ansioita tämän verran vuodessa
        self.salary_const_student = 0.0250*self.timestep # opiskelu pienentää leikkausta tämän verran vuodessa
        self.salary_const_student_final = 0.05 # opiskelu pienentää leikkausta tämän verran vuodessa

        # mu lähellä vanhuuseläkeikää
        self.max_mu_age  =  self.min_retirementage+15.0 # tätä pidempää ei lisäpenaltyä

        # miesten utiliteetti-parametrit
        if True:
            self.men_mu_scale_kokoaika_before = 0.070 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_scale_kokoaika_after = 0.040 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_age  =  self.min_retirementage - 4.0
        else:
            self.men_mu_scale_kokoaika_before = self.workfactor_m * 0.040 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_scale_kokoaika_after = self.workfactor_m * 0.025 # how much penalty is associated with work increase with age after mu_age
            self.men_mu_age  =  self.min_retirementage - 10.0

        self.men_kappa_hoitovapaa = 0.080 # hyöty henkilölle hoitovapaalla olosta
        self.men_kappa_under_3y = 0.000
        self.men_kappa_under_3y_single = 0.150
        self.men_kappa_under_7y = 0.000
        self.men_kappa_under_7y_single = 0.050
        self.men_kappa_ve = 0.0
        self.men_kappa_ve_spouse = 0.200
        self.men_kappa_pinkslip_young = -0.100
        self.men_kappa_pinkslip_young_tmtuki = -0.200 # kuvaa sitä, että toimeentulotuessa huomioidaan varat (joita ei ole mallissa)
        self.men_kappa_pinkslip_middle = -0.100
        self.men_kappa_pinkslip_elderly = -0.200
        self.men_kappa_pinkslip_putki = -0.200
        self.men_kappa_param =  self.workfactor_m * np.array([-0.310, -0.340, -0.390, -0.480, -0.600, -1.000 ]) # np.array([-0.410, -0.450, -0.470, -0.500, -0.590, -1.650 ]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h
        self.men_kappa_breadwinner = 0.9 * self.men_kappa_param
        self.men_student_kappa_param = np.array([0.0, 0.0, 0.0, -100.0, -100.0, -100.0]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h

        # naisten utiliteetti-parametrit
        if True:
            self.women_mu_scale_kokoaika_before = 0.050 # how much penalty is associated with work increase with age after mu_age
            self.women_mu_scale_kokoaika_after = 0.060  # how much penalty is associated with work increase with age after mu_age
            self.women_mu_age  =  self.min_retirementage - 4.0 
        else:
            self.women_mu_scale_kokoaika_before = self.workfactor_w * 0.045 # how much penalty is associated with work increase with age after mu_age
            self.women_mu_scale_kokoaika_after = self.workfactor_w * 0.030  # how much penalty is associated with work increase with age after mu_age
            self.women_mu_age  =  self.min_retirementage - 10.0 

        self.women_kappa_hoitovapaa = 0.080
        self.women_kappa_under_3y = 0.100
        self.women_kappa_under_3y_single = 0.300
        self.women_kappa_under_7y = 0.020
        self.women_kappa_under_7y_single = 0.200
        self.women_kappa_ve = 0.0
        self.women_kappa_ve_spouse = 0.2
        self.women_kappa_pinkslip_young = -0.100
        self.women_kappa_pinkslip_young_tmtuki = -0.100 # kuvaa sitä, että toimeentulotuessa huomioidaan varat (joita ei ole mallissa)
        self.women_kappa_pinkslip_middle = -0.100
        self.women_kappa_pinkslip_elderly = -0.100
        self.women_kappa_pinkslip_putki = -0.200
        self.women_kappa_param = self.workfactor_w * np.array([-0.310, -0.340, -0.390, -0.480, -0.600, -1.000]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h
        self.women_student_kappa_param = np.array([0.0, 0.0, 0.0, -100.0, -100.0, -100.0]) # osa-aika 8h, 16h, 24h, kokoaika 32h, 40h, 48h

        self.both_kappa_hoitovapaa = -1.0 # penalty, joka estää molempia menemästä hoitovapaalle yhtävaikaa

        # miesten ja naisten utiliteetti-parametrit
        self.kappa_student = 0.0
        self.kappa_svpaivaraha = 0.5

    def map_pt_kappa(self,pt_factor,nu,div):
        return (1-nu)/nu*math.log(1-pt_factor/div)

    def map_pt_kappa_v2(self,pt_factor,g):
        n=round(pt_factor*4.0)-1
        #print(n,pt_factor,'v2')
        if g<3:
            return self.men_kappa_param[n]
        else:
            return self.women_kappa_param[n]

    def map_pt_kappa_v3(self,pt_factor,g,prefnoise,married: int):
        map_of_reduction=np.array([8/40,16/40,24/40,32/40,40/40,48/40])
        n = (np.abs(map_of_reduction - pt_factor)).argmin()
        if g<3:
            if married:
                return self.men_kappa_breadwinner[n]+prefnoise*pt_factor
            else:
                return self.men_kappa_param[n]+prefnoise*pt_factor
        else:
            return self.women_kappa_param[n]+prefnoise*pt_factor

    def map_pt_kappa_v3_student(self,pt_factor,g):
        map_of_reduction=np.array([0/40,8/40,16/40,32/40,40/40,48/40])
        n = (np.abs(map_of_reduction - pt_factor)).argmin()
        if g<3:
            return self.men_student_kappa_param[n]
        else:
            return self.women_student_kappa_param[n]

    def map_pt_kappa_TU(self,pt_factor,g):
        '''
        Trabandt-Uhlig

        self.x_kappa_fii is Frisch's elasticity for gender x
        self.x_kappa_pt is weight of effort for gender x
        '''
        if g<3:
            return self.men_kappa_pt*pt_factor**(1.0+1.0/self.men_kappa_fii)
        else:
            return self.women_kappa_pt*pt_factor**(1.0+1.0/self.women_kappa_fii)
        
    def log_get_downsalaryconst(self,age: float,g: int):
        if g < 3:
            if age < 30:
                return 0
            elif age < 40:
                return self.salary_const_down_men_30
            elif age < 50:
                return self.salary_const_down_men_40
            elif age < 60:
                return self.salary_const_down_men_50
            else:
                return self.salary_const_down_men_60
        else:
            if age < 30:
                return 0
            elif age < 40:
                return self.salary_const_down_women_30
            elif age < 50:
                return self.salary_const_down_women_40
            elif age < 60:
                return self.salary_const_down_women_50
            else:
                return self.salary_const_down_women_60
        

    def log_get_kappa(self,age: float,g: int,employment_state: int,pinkslip: bool,
                        pt_factor: float, children_under_3y: int, children_under_7y: int, married: int, spouse_state: int, prefnoise: float) -> float:
        '''
        Returns the kappa parameter based on the given inputs.
        '''
        # kappa tells how much person values free-time
        if g<3: # miehet
            #kappa_kokoaika = self.men_kappa_fulltime
            mu_scale_work_before = self.men_mu_scale_kokoaika_before * pt_factor
            mu_scale_work_after = self.men_mu_scale_kokoaika_after * pt_factor

            mu_age = self.men_mu_age
            if employment_state in {1,10,8,9}:
                kappa_tyo = self.map_pt_kappa_v3(pt_factor,g,prefnoise,married)
            #elif employment_state in {12}:
            #    kappa_tyo = self.map_pt_kappa_v3_student(pt_factor,g)
            else:
                kappa_tyo = 0

            if children_under_7y>0 and employment_state in {1,10}:
                if children_under_3y>0:
                    if married == 0:
                        kappa_tyo += -self.men_kappa_under_3y_single * pt_factor 
                    else:
                        kappa_tyo += -self.men_kappa_under_3y * pt_factor 
                else:
                    if married == 0:
                        kappa_tyo += -self.men_kappa_under_7y_single * pt_factor 
                    else:
                        kappa_tyo += -self.men_kappa_under_7y * pt_factor 

            kappa_hoitovapaa = self.men_kappa_hoitovapaa
            kappa_ve = self.men_kappa_ve
            kappa_pinkslip_putki = self.men_kappa_pinkslip_putki
            if age >= 55:
                kappa_pinkslip = self.men_kappa_pinkslip_elderly
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_elderly
            elif age > 25:
                kappa_pinkslip = self.men_kappa_pinkslip_middle
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_middle
            else:
                kappa_pinkslip = self.men_kappa_pinkslip_young
                kappa_pinkslip_tmtuki = self.men_kappa_pinkslip_young_tmtuki

            # spouse retired => main has no qualms with exiting work force
            if married>0 and spouse_state in {2,3}: # disab included
                kappa_ve += self.men_kappa_ve_spouse

        else: # naiset
            # women_kappa_fulltime
            mu_scale_work_before = self.women_mu_scale_kokoaika_before * pt_factor 
            mu_scale_work_after = self.women_mu_scale_kokoaika_after * pt_factor 
            mu_age = self.women_mu_age

            if employment_state in {1,10,8,9}:
                kappa_tyo = self.map_pt_kappa_v3(pt_factor,g,prefnoise,married)
            #elif employment_state in {12}:
            #    kappa_tyo = self.map_pt_kappa_v3_student(pt_factor,g)
            else:
                kappa_tyo = 0

            # vain naisille lapsipenalty
            if children_under_7y>0 and employment_state in {1,10}:
                if children_under_3y>0:
                    if married == 0:
                        kappa_tyo += -self.women_kappa_under_3y_single * pt_factor 
                    else:
                        kappa_tyo += -self.women_kappa_under_3y * pt_factor 
                else:
                    if married == 0:
                        kappa_tyo += -self.women_kappa_under_7y_single * pt_factor 
                    else:
                        kappa_tyo += -self.women_kappa_under_7y * pt_factor 

            kappa_hoitovapaa = self.women_kappa_hoitovapaa
            kappa_ve = self.women_kappa_ve
            kappa_pinkslip_putki = self.women_kappa_pinkslip_putki
            if age>=55:
                kappa_pinkslip = self.women_kappa_pinkslip_elderly
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_elderly
            elif age>25:
                kappa_pinkslip = self.women_kappa_pinkslip_middle
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_middle
            else:
                kappa_pinkslip = self.women_kappa_pinkslip_young
                kappa_pinkslip_tmtuki = self.women_kappa_pinkslip_young_tmtuki

            # spouse retired => main has no qualms with exiting work force
            if married>0 and spouse_state in {2,3}: # disab included
                kappa_ve += self.women_kappa_ve_spouse

        if pinkslip: # irtisanottu
            kappa_pinkslip = 0 # irtisanotuille ei vaikutuksia
            kappa_pinkslip_putki = 0
            kappa_pinkslip_tmtuki = 0

        if age>mu_age and employment_state in {1,8,9,10}:
            mage_after=max(0,age-self.min_retirementage)
            mage_before=max(0,min(self.min_retirementage,age)-min(self.min_retirementage,mu_age))
            if employment_state in {1,9}:
                kappa_tyo += -mu_scale_work_before * mage_before -mu_scale_work_after * mage_after
            elif employment_state in {8,10}:
                kappa_tyo += -mu_scale_work_before * mage_before -mu_scale_work_after * mage_after

        if employment_state in {1,9}:
            kappa = kappa_tyo
        elif employment_state in {8,10}:
            kappa = kappa_tyo
        elif employment_state in {0}:
            kappa = kappa_pinkslip
        elif employment_state in {4}:
            kappa = kappa_pinkslip_putki 
        elif employment_state in {13}:
            kappa = kappa_pinkslip_tmtuki
        elif employment_state == 2: 
            kappa = kappa_ve 
        elif employment_state == 7:
            kappa = kappa_hoitovapaa
        elif employment_state == 11:
            kappa = 0 
        elif employment_state == 12:
            kappa = self.kappa_student  # + kappa_tyo
        elif employment_state == 14:
            kappa = -self.kappa_svpaivaraha 
        else: # states 3, 5, 6, 15
            kappa = 0 

        '''
        Penalty for both spouses being on parental leaves at the same time
        '''
        if employment_state in {5,6,7} and spouse_state in {5,6,7}:
            kappa += self.both_kappa_hoitovapaa

        return kappa

    def log_utility(self,income: float,employment_state: int,age: float,g: int=0,pinkslip: bool=False,prefnoise: int=0,
                    spouse:int=0,debug: bool=False,pt_factor: float=0,children_under_3y: int=0,children_under_7y: int=0,spouse_empstate: int=-1):
        '''
        Log-utiliteettifunktio muokattuna lähteestä Määttänen, 2013 & Hakola & Määttänen, 2005

        Tulot _income_ ovat vuositasolla, jotta askelpituuden muutos ei vaikuta vapaa-aika-vakioihin
        Tämä versio on parametrisoitu optimoijaa varten

        nettotulot skaalataan palkkojen kasvulla
        tällöin eri vuosien utiliteetit ovat samassa skaalassa
        '''

        if employment_state==15:
            return 0,0

        kappa = self.log_get_kappa(age,g,employment_state,pinkslip,pt_factor,children_under_3y,children_under_7y,spouse,spouse_empstate,prefnoise)

        # hyöty/score
        #
        # housing:ia ei ole eroteltu muusta kulutuksesta. Tässä on kehittämisen paikka.
        # esim. wc + (1-w)h olisi perusteltu
        #
        u=math.log(income/self.salaryinflationfactor)+kappa
        equ=(income/self.salaryinflationfactor)*math.exp(kappa)

        if math.isinf(u) and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        if income<1 and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        return u/10.0,equ # tulot ovat vuositasolla, skaalataan hyöty välille 0,1


    def CRRA(self,net: float):
        '''
        Isoelastic utility function
        A common setting is self.CRRA_eta=1.5
        When CRRA_eta==1.0, it reduces to log utility
        '''
        return ((net)**(1.0-self.CRRA_eta)-1.0)/(1-self.CRRA_eta)

    def CRRA_utility(self,income: float,employment_state: int,age,g=0,pinkslip: bool = False,prefnoise=0,spouse=0,debug=False,spouse_empstate=-1,pt_factor=0,children_under_3y=0,children_under_7y=0):
        '''
        CRRA-utiliteettifunktio

        Tulot _income_ ovat vuositasolla, jotta askelpituuden muutos ei vaikuta vapaa-aika-vakioihin
        Tämä versio on parametrisoitu optimoijaa varten
        '''

        if employment_state==15:
            return 0,0

        kappa = self.log_get_kappa(age,g,employment_state,pinkslip,pt_factor,children_under_3y,children_under_7y,spouse,spouse_empstate,prefnoise)

        # hyäty/score
        u = self.CRRA(income/self.salaryinflationfactor)+kappa
        equ=(income/self.salaryinflationfactor)*math.exp(kappa)

        if math.isinf(u) and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        if income<1 and debug:
            print(f'inf: state {employment_state} spouse {spouse} sp_state {spouse_empstate} netto {income}')

        return u/20,equ # tulot ovat vuositasolla, mutta skaalataan hyäty

    def set_parameters(self,**kwargs):
        if 'kwargs' in kwargs:
            kwarg=kwargs['kwargs']
        else:
            kwarg=kwargs

        kwarg['include_joustavahoitoraha']=True

        for key, value in kwarg.items():
            if key=='ben':
                if value is not None:
                    if value=='benefitsHO':
                        self.custom_ben = fin_benefits.BenefitsHO
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    elif value=='BenefitsPuoliväliriihi2025':
                        self.custom_ben = fin_benefits.BenefitsPuoliväliriihi2025
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    elif value=='benefits':
                        self.custom_ben=fin_benefits.Benefits
                    elif value=='basicIncomeBenefits':
                        self.custom_ben = fin_benefits.BasicIncomeBenefits
                    elif value=='benefitsYleistuki':
                        self.custom_ben = fin_benefits.BenefitsYleistuki
                        self.suojasaanto_toe58 = False
                        self.ansiopvraha_toe = 1.0
                    else:
                        print('ERROR: unknown ben')
            if key=='step':
                if value is not None:
                    self.timestep=value
            elif key=='retage70':
                if value is not None:
                    self.retage70 = value
            elif key=='eak70':
                if value is not None:
                    self.eak70 = value
            elif key=='tulevaaika70':
                if value is not None:
                    self.tulevaaika70 = value
            elif key=='mortplot':
                if value is not None:
                    self.mortplot=value
            elif key=='silent':
                if value is not None:
                    self.silent=value
            elif key=='include_emtr':
                if value is not None:
                    self.include_emtr=value
            elif key=='couple_equivalence_scale':
                if value is not None:
                    self.couple_equivalence_scale=value
            elif key=='unemp_limit_reemp':
                if value is not None:
                    self.unemp_limit_reemp=value
            elif key=='mortstop':
                if value is not None:
                    self.mortstop=value
            elif key=='gamma':
                if value is not None:
                    self.annual_gamma=value
            elif key=='use_sigma_reduction':
                if value is not None:
                    self.use_sigma_reduction=value
            elif key=='train':
                if value is not None:
                    self.train=value
            elif key=='min_age':
                if value is not None:
                    self.min_age=value
            elif key=='max_age':
                if value is not None:
                    self.max_age=value
            elif key=='min_retirementage':
                if value is not None:
                    self.min_retirementage:float=value
            elif key=='max_retirementage':
                if value is not None:
                    self.max_retirementage:int=value
            elif key=='mortality':
                if value is not None:
                    self.include_mort=value
            if key=='ansiopvraha_toe':
                if value is not None:
                    self.ansiopvraha_toe=value
            elif key=='ansiopvraha_kesto500':
                if value is not None:
                    self.ansiopvraha_kesto500=value
            elif key=='ansiopvraha_kesto400':
                if value is not None:
                    self.ansiopvraha_kesto400=value
            elif key=='ansiopvraha_kesto300':
                if value is not None:
                    self.ansiopvraha_kesto300=value
            elif key=='perustulo':
                if value is not None:
                    self.perustulo=value
                    self.universalcredit=False
            elif key=='universalcredit':
                if value is not None:
                    self.perustulo=False
                    self.universalcredit=value
            elif key=='randomness':
                if value is not None:
                    self.randomness=value
            elif key=='pinkslip':
                if value is not None:
                    self.include_pinkslip=value
            elif key=='karenssi_kesto':
                if value is not None:
                    self.karenssi_kesto=value
            elif key=='include_putki':
                if value is not None:
                    self.include_putki=value
            #elif key=='include_preferencenoise':
            #    if value is not None:
            #        self.include_preferencenoise=value
            elif key=='plotdebug':
                if value is not None:
                    self.plotdebug=value
            #elif key=='preferencenoise_level':
            #    if value is not None:
            #        self.preferencenoise_std=value
            elif key=='additional_income_tax':
                if value is not None:
                    self.additional_income_tax=value
            elif key=='additional_income_tax_high':
                if value is not None:
                    self.additional_income_tax_high=value
            elif key=='additional_tyel_premium':
                if value is not None:
                    self.additional_tyel_premium=value
            elif key=='additional_kunnallisvero':
                if value is not None:
                    self.additional_kunnallisvero=value
            elif key=='scale_tyel_accrual':
                if value is not None:
                    self.scale_tyel_accrual=value
            elif key=='year':
                if value is not None:
                    self.year=value
            elif key=='scale_additional_tyel_accrual':
                if value is not None:
                    self.scale_additional_tyel_accrual=value
            elif key=='include_halftoe':
                if value is not None:
                    self.include_halftoe=value
            elif key=='porrasta_toe':
                if value is not None:
                    self.porrasta_toe=value
            elif key=='include_ove':
                if value is not None:
                    self.include_ove=value
            elif key=='deterministic':
                if value is not None:
                    self.include_ove=value

        if self.custom_ben is not None:
            self.ben = self.custom_ben(**kwargs)
        elif self.perustulo:
            self.ben = fin_benefits.BasicIncomeBenefits(**kwargs)
        elif self.universalcredit:
            self.ben = fin_benefits.BenefitsUC(**kwargs)
        else:
            self.ben = fin_benefits.Benefits(**kwargs)

    def set_utility_params(self,**kwargs):
        if 'kwargs' in kwargs:
            kwarg=kwargs['kwargs']
        else:
            kwarg={}

        for key, value in kwarg.items():
            if key=='men_kappa_fulltime':
                if value is not None:
                    self.men_kappa_fulltime=value
            elif key=='women_kappa_fulltime':
                if value is not None:
                    self.women_kappa_fulltime=value
            elif key=='men_mu_scale':
                if value is not None:
                    self.men_mu_scale=value
            elif key=='women_mu_scale':
                if value is not None:
                    self.women_mu_scale=value
            elif key=='men_mu_age':
                if value is not None:
                    self.men_mu_age=value
            elif key=='women_mu_age':
                if value is not None:
                    self.women_mu_age=value
            elif key=='men_kappa_osaaika':
                if value is not None:
                    self.men_kappa_osaaika=value
            elif key=='women_kappa_osaaika':
                if value is not None:
                    self.women_kappa_osaaika=value
            elif key=='men_kappa_hoitovapaa':
                if value is not None:
                    self.men_kappa_hoitovapaa=value
            elif key=='women_kappa_hoitovapaa':
                if value is not None:
                    self.women_kappa_hoitovapaa=value
            elif key=='men_kappa_ve':
                if value is not None:
                    self.men_kappa_ve=value
            elif key=='women_kappa_ve':
                if value is not None:
                    self.women_kappa_ve=value
            elif key=='kappa_pinkslip':
                if value is not None:
                    self.kappa_pinkslip=value

    def map_age(self,age: float,start_zero: bool=False):
        if start_zero:
            return round((age)*self.inv_timestep)
        else:
            return round((age-self.min_age)*self.inv_timestep)


    ##############
    ### RESET ####
    ##############

    def reset(self,init: Optional[float] =None, seed: Optional[int] = None, options: Optional[dict] = None):
        '''
        Open AI-interfacen mukainen reset-funktio, joka nollaa laskennan alkutilaan
        '''
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        self.env_seed(move_seed=seed, init_seed=seed)

        self.init_state()
        self.steps_beyond_done = None

        if self.mortplot:
            self.plotdebug=False

        if self.plotdebug:
            self.render()

        statenames = self.states.get_state_name()
        if not np.logical_and(self.state >= self.low, self.state <= self.high).all():
            print('reset FAILED')
            for k in range(self.state.shape[0]):
                if np.logical_or(self.state[k] < self.low[k], self.state[k] > self.high[k]):
                    aa='*'
                else:
                    aa=''
                name=statenames[k]
                print(f'{aa} {k} {name}:',self.state[k],'dl =',self.state[k]-self.low[k],'dh =',self.high[k] - self.state[k],'[',self.low[k],';',self.high[k],']')

        info = {}

        return np.array(self.state,dtype=np.float32), info


    #############
    ### INITIAL STATE
    #############

    def get_wagereduction(self,employment_state,group,maxred=0.0,pink=False):
        pink = pink
        wage_reduction = 0.0
        if employment_state==0: # työtön, ER
            wage_reduction=self.rng_uniform(0.0,0.25)
        elif employment_state==13: # työtön, tm-tuki
            wage_reduction=self.rng_uniform(0.10,0.40) # 20-70
        elif employment_state==1:
            if group in {0,3}:
                wage_reduction=self.rng_uniform(maxred,0.30) # 20-70
            else:
                wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
        elif employment_state in {5,6,7}:
            wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
            pink=True
        elif employment_state==10: # Parttime
            if group in {0,3}:
                wage_reduction=self.rng_uniform(maxred,0.30) # 20-70
            else:
                wage_reduction=self.rng_uniform(maxred,0.10) # 20-70
        elif employment_state==12: # opiskelija
            if group in {0,3}:
                wage_reduction=self.rng_uniform(0.0,0.20)
            else:
                wage_reduction=self.rng_uniform(0.0,0.40)
        elif employment_state==11: # outsider
            if group in {0,3}:
                wage_reduction=self.rng_uniform(0.10,0.50) # 15-50
            else:
                wage_reduction=self.rng_uniform(0.0,0.20) # 15-50
        elif employment_state==3:
            wage_reduction=0.60
        elif employment_state==2:
            wage_reduction=0.60
        
        if employment_state==10: 
            main_pt_action=1 # alussa suurin osa opiskelijoita
        elif employment_state==1:
            main_pt_action=1
        else:
            main_pt_action=0

        return wage_reduction,pink,main_pt_action    

    def get_initial_state(self,puoliso: int,is_spouse:bool=False,initialage: int=18,main_g: int=0): # init_g: int=-1
        '''
        Alusta tila

        tässä satunnaisuus peräisin random -kirjastosta, kaikkialla muualla np.random -kirjastosta
        random-alustus koskee siten vain alkutilaa, np.random-alustus muuta

        tähän pitää lisätä maahanmuutto ja maastamuuutto
        '''
        
        if initialage is None:
            age = int(self.min_age)
        else:
            age = initialage

        pension=0
        time_in_state=0
        pink=False
        toe=0
        toekesto=0
        tyohist=0
        wage_reduction=0
        used_unemp_benefit=0
        unemp_after_ra=0
        unempwage=0
        unempwage_basis=0
        children_under3=0
        children_under7=0
        children_under18=0
        alkanut_ansiosidonnainen=False
        toe58=False
        unemp_benefit_left=0
        ove_paid=False
        kassanjasenyys=False
        paid_pension=0
        kansanelake=0
        tyoelake_maksussa=0
        main_pt_action=1
        main_paid_wage=0
        basis_wage=0
        karenssia_jaljella=0
        humancapital = 0

        if is_spouse:
            gender=1
            # Lasketaan puolisopainot sen mukaan, miten eri ryhmät menevät naimisiin keskenään. Tämä on tärkeää, koska eri ryhmien palkkatasot ja työllisyysasteet eroavat toisistaan.
            spouse_g = np.zeros((3,self.group_weights.shape[1]))
            # yritetään arvioida, mikä osuus eri ryhmissä menee naimisiin minkäkin ryhmän kanssa.
            for k in range(3):
                spouse_g[k,:] = self.marriage_probs[k,:]*self.group_weights[1,:]/np.sum(self.marriage_probs[k,:]*self.group_weights[1,:]) # self.group_weights[1,:]
            #print('spouse_g',spouse_g)
            #print('group_weights',self.group_weights[1,:])
            # lasketaan ero sen välillä, paljonko ryhmässä pitäisi olla väkeä ja korjataan.
            diff = np.maximum(0,self.group_weights[1,:] - np.sum(spouse_g*self.group_weights[0,:],axis=1))
            spouse_g += np.diag(diff)
            #print('diff',diff)
            #print('spouse_g',spouse_g)
            # vanha malli, joossa puolisopainot laskettiin vain ryhmän painojen mukaan
            #spouse_g = self.group_weights[1,:]
            group = self.rng_choice(np.array([3,4,5],dtype=int),spouse_g[main_g,:])
        else:
            gender=0
            group=self.rng_choice(np.array([0,1,2],dtype=int),self.group_weights[0,:])

        employment_state=self.rng_choice(np.array([13,0,1,10,3,11,12],dtype=int),self.initial_weights[group,:])

        self.init_infostate(age=age,spouse=is_spouse)

        initial_salary=None

        # set up salary for the entire career
        if is_spouse:
            self.wages_spouse.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)
        else:
            self.wages_main.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)

        maxred = self.get_min_wagereduction(group)
        wage_reduction,pink,main_pt_action = self.get_wagereduction(employment_state,group,maxred=maxred,pink=pink)

        if is_spouse:
            old_wage = self.get_spousewage(self.min_age,wage_reduction)
        else:
            old_wage = self.get_wage(self.min_age,wage_reduction)

        next_wage=old_wage

        main_paid_wage,main_pt_factor,_ = self.get_paid_wage(old_wage,employment_state,main_pt_action,old_wage,0)

        if age<20:
            if employment_state==0:
                tyohist=1.0
                toe=0.0
                toekesto=1.0
                used_unemp_benefit=0.0
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=0
            elif employment_state==1:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==10:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==13:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
        else:
            if employment_state==0:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=self.rng_uniform(0.0,28/12)
                toekesto=toe
                used_unemp_benefit=self.rng_uniform(0.0,2.0)
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=self.rng_uniform(0.0,90_000.0)
            elif employment_state==13:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==10:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,30_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,40_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0

        if employment_state in {1,10}:
            unempwage=old_wage

        unemp_benefit_left = self.comp_unempdays_left(used_unemp_benefit,tyohist,age,toe,employment_state,alkanut_ansiosidonnainen,toe58,toe)

        # set up unemp fund membership
        if employment_state in set([0,4]):
            self.set_kassanjasenyys(1)
            kassanjasenyys=True
        else:
            sattuma = self.np_random.random()
            t=round((age-self.min_age)/self.timestep)

            toissa = self.initial_weights[group,2]+self.initial_weights[group,3] # kokoaika + osa-aika
            osuus = self.kassanjasenyys_rate[t]
            if employment_state in set([1,10]):
                if osuus > toissa:
                    self.set_kassanjasenyys(1)
                else:
                    rate = osuus / toissa 
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 
            else:
                if osuus > toissa:
                    rate = osuus - toissa
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 

            kassanjasenyys = bool(self.get_kassanjasenyys())

        lleft = self.comp_life_left(group,age)
        until_disab = self.comp_until_disab(group,age,employment_state)
        until_student = self.comp_time_to_study(employment_state,age,group)
        until_outsider = self.comp_time_to_outsider(employment_state,age,group,0)

        return employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,main_pt_action,main_paid_wage,basis_wage,\
            lleft,until_disab,until_student,until_outsider,karenssia_jaljella,humancapital,self.draw_prefnoise(group)


    def get_initial_state_immigration(self,puoliso: int,is_spouse:bool=False,init_g: int=-1,initialage: int=18):
        '''
        Alusta tila maahanmuuttajille

        tässä satunnaisuus peräisin random -kirjastosta, kaikkialla muualla np.random -kirjastosta
        random-alustus koskee siten vain alkutilaa, np.random-alustus muuta

        tähän pitää lisätä maahanmuutto ja maastamuuutto
        '''
        
        if initialage is None:
            age = int(self.min_age)
        else:
            age = initialage

        pension=0
        time_in_state=0
        pink=False
        toe=0
        toekesto=0
        tyohist=0
        wage_reduction=0
        used_unemp_benefit=0
        unemp_after_ra=0
        unempwage=0
        unempwage_basis=0
        children_under3=0
        children_under7=0
        children_under18=0
        alkanut_ansiosidonnainen=False
        toe58=False
        unemp_benefit_left=0
        ove_paid=False
        kassanjasenyys=False
        paid_pension=0
        kansanelake=0
        tyoelake_maksussa=0
        main_pt_action=1
        main_paid_wage=0
        basis_wage=0
        karenssia_jaljella=0
        humancapital = 0

        if is_spouse:
            gender=1
            group = self.rng_choice(np.array([3,4,5],dtype=int),self.group_weights[1,:])
        else:
            gender=0
            group=self.rng_choice(np.array([0,1,2],dtype=int),self.group_weights[0,:])

        employment_state=self.rng_choice(np.array([13,0,1,10,3,11,12],dtype=int),self.initial_weights[group,:])

        self.init_infostate(age=age,spouse=is_spouse)

        initial_salary=None

        # set up salary for the entire career
        if is_spouse:
            self.wages_spouse.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)
        else:
            self.wages_main.compute_salary(group=group,initial_salary=initial_salary,rng=self.np_random)

        maxred = self.get_min_wagereduction(group)
        wage_reduction,pink,main_pt_action = self.get_wagereduction(employment_state,group,maxred=maxred,pink=pink)

        if is_spouse:
            old_wage = self.get_spousewage(self.min_age,wage_reduction)
        else:
            old_wage = self.get_wage(self.min_age,wage_reduction)

        next_wage=old_wage

        main_paid_wage,main_pt_factor,_ = self.get_paid_wage(old_wage,employment_state,main_pt_action,old_wage,0)

        if age<20:
            if employment_state==0:
                tyohist=1.0
                toe=0.0
                toekesto=1.0
                used_unemp_benefit=0.0
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=0
            elif employment_state==1:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==10:
                tyohist=1.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==13:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=pension
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
        else:
            if employment_state==0:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=self.rng_uniform(0.0,28/12)
                toekesto=toe
                used_unemp_benefit=self.rng_uniform(0.0,2.0)
                unempwage_basis=old_wage
                alkanut_ansiosidonnainen=True
                unempwage=self.rng_uniform(0.0,90_000.0)
            elif employment_state==13:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==10:
                tyohist=self.rng_uniform(0.0,age-18)
                toe=0.0
                toekesto=toe
                used_unemp_benefit=2.0
            elif employment_state==12:
                tyohist=0.0
                toe=0.0
                used_unemp_benefit=0.0
            elif employment_state==11:
                tyohist=0.0
                toe=0.0
            elif employment_state==3:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,30_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso,disability=True)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0
            elif employment_state==2:
                wage5y=next_wage
                tyoelake_maksussa=self.rng_uniform(0.0,40_000)
                # takuueläke voidaan huomioida jo tässä
                kansanelake = self.ben.laske_kansanelake(age,tyoelake_maksussa/12,1-puoliso)*12 # ben-modulissa palkat kk-tasolla
                if self.plotdebug:
                    print('tyoelake',tyoelake_maksussa,'kansanelake',kansanelake)
                pension=0

        if employment_state in {1,10}:
            unempwage=old_wage

        unemp_benefit_left = self.comp_unempdays_left(used_unemp_benefit,tyohist,age,toe,employment_state,alkanut_ansiosidonnainen,toe58,toe)

        # set up unemp fund membership
        if employment_state in set([0,4]):
            self.set_kassanjasenyys(1)
            kassanjasenyys=1
        else:
            sattuma = self.np_random.random()
            t=round((age-self.min_age)/self.timestep)

            toissa = self.initial_weights[group,2]+self.initial_weights[group,3] # kokoaika + osa-aika
            osuus = self.kassanjasenyys_rate[t]
            if employment_state in set([1,10]):
                if osuus > toissa:
                    self.set_kassanjasenyys(1)
                else:
                    rate = osuus / toissa 
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 
            else:
                if osuus > toissa:
                    rate = osuus - toissa
                    if sattuma<rate:
                        self.set_kassanjasenyys(1)
                    else:
                        self.set_kassanjasenyys(0) 

            kassanjasenyys = self.get_kassanjasenyys()

        lleft = self.comp_life_left(group,age)
        until_disab = self.comp_until_disab(group,age,employment_state)
        until_student = self.comp_time_to_study(employment_state,age,group)
        until_outsider = self.comp_time_to_outsider(employment_state,age,group,False)

        return employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,main_pt_action,main_paid_wage,basis_wage,\
            lleft,until_disab,until_student,until_outsider,karenssia_jaljella,humancapital,self.draw_prefnoise(group)

    def update_prefnoise(self,prefnoise,g) -> float:
        '''
        Työllisyyspreferenssin AR(1)-päivitys yhdelle neljännekselle
        '''
        if g<3:
            return min(1.0,max(-1.0,self.preferencenoise_men_rho * prefnoise + self.np_random.normal(loc=0.0,scale=self.preferencenoise_men_std)))
        else:
            return min(1.0,max(-1.0,self.preferencenoise_women_rho * prefnoise + self.np_random.normal(loc=0.0,scale=self.preferencenoise_women_std)))

    def draw_prefnoise(self,g) -> float:
        '''
        Henkilökohtainen työllisyyspreferenssin hajonta alkutilassa
        '''
        if g<3:
            return min(1.0,max(-1.0,self.np_random.normal(loc=0.0,scale=self.preferencenoise_men_ini_std)))
        else:
            return min(1.0,max(-1.0,self.np_random.normal(loc=0.0,scale=self.preferencenoise_women_ini_std)))
        #else:
        #     return 0.0

    def init_state(self):

        if self.randomness:
            rn = self.np_random.random()
        else:
            rn = 0

        if self.rates.get_initial_marriage_ratio()>rn:
            puoliso=True
        else:
            puoliso=False

        employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,\
            main_pt_action,main_paid_wage,main_basis_wage,main_life_left,main_until_disab,\
            main_until_student,main_until_outsider,main_karenssia_jaljella,main_humancapital,main_prefnoise\
             = self.get_initial_state(puoliso,is_spouse=False)

        self.main_dis_wage5y=0
        self.spouse_dis_wage5y=0

        spouse_empstate,spouse_g,spouse_pension,spouse_old_paid_wage,_,spouse_time_in_state,puoliso_paid_pension,puoliso_pink,puoliso_toe,\
            puoliso_toekesto,puoliso_tyohist,puoliso_next_wage,\
            puoliso_used_unemp_benefit,spouse_wage_reduction,puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,\
            _,_,_,puoliso_unemp_benefit_left,puoliso_alkanut_ansiosidonnainen,puoliso_toe58,\
            puoliso_ove_paid,puoliso_kassanjasenyys,spouse_kansanelake,spouse_tyoelake_maksussa,\
            spouse_pt_action,spouse_paid_wage,spouse_basis_wage,spouse_life_left,spouse_until_disab,\
            spouse_until_student,spouse_until_outsider,spouse_karenssia_jaljella,spouse_humancapital,spouse_prefnoise\
             = self.get_initial_state(puoliso,is_spouse=True,main_g=group) # init_g=group

        until_child = self.comp_until_birth(spouse_g,age,children_under18,initial=True)
        time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,group,spouse_g)

        # tarvitseeko alkutilassa laskea muita tietoja uusiksi? ei kait

        if self.plotdebug:
            print(f'emp {employment_state} g {group} old_wage {old_wage} next_wage {next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'emp {spouse_empstate} g {spouse_g} old_wage {spouse_old_paid_wage} next_wage {puoliso_next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'main lf {main_life_left} years; ud {main_until_disab} y')
            print(f'spouse lf {spouse_life_left} years; ud {spouse_until_disab} y')
            print(f'until child {until_child} until marriage {time_to_marriage} until divorce {time_to_divorce}')

        self.pt_actions = (main_pt_action,spouse_pt_action)
        self.state = self.states.state_encode(employment_state,group,spouse_g,pension,old_wage,age,
                                       time_in_state,tyoelake_maksussa,pink,toe,toekesto,tyohist,next_wage,
                                       used_unemp_benefit,wage_reduction,unemp_after_ra,
                                       unempwage,unempwage_basis,
                                       children_under3,children_under7,children_under18,
                                       unemp_benefit_left,alkanut_ansiosidonnainen,toe58,
                                       ove_paid,kassanjasenyys,
                                       puoliso,spouse_empstate,spouse_old_paid_wage,spouse_pension,
                                       spouse_wage_reduction,spouse_tyoelake_maksussa, puoliso_next_wage,
                                       puoliso_used_unemp_benefit,puoliso_unemp_benefit_left,
                                       puoliso_unemp_after_ra,
                                       puoliso_unempwage,puoliso_unempwage_basis,
                                       puoliso_alkanut_ansiosidonnainen,puoliso_toe58,puoliso_toe,
                                       puoliso_toekesto,puoliso_tyohist,spouse_time_in_state,
                                       puoliso_pink,puoliso_ove_paid,
                                       kansanelake,spouse_kansanelake,
                                       main_paid_wage,spouse_paid_wage,
                                       main_basis_wage,spouse_basis_wage,
                                       main_life_left,spouse_life_left,
                                       main_until_disab,spouse_until_disab,
                                       time_to_marriage,time_to_divorce,until_child,
                                       main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider,
                                       main_karenssia_jaljella,spouse_karenssia_jaljella,main_humancapital,spouse_humancapital,
                                       main_prefnoise,spouse_prefnoise)
        
    def init_immigration_state(self):

        if self.randomness:
            rn = self.np_random.random()
        else:
            rn = 0

        age = self.rates.get_immigration_age(year=self.year)

        if self.rates.get_initial_marriage_ratio_v12(age,immigration=True)>rn:
            puoliso=True
        else:
            puoliso=False

        employment_state,group,pension,old_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,next_wage,\
            used_unemp_benefit,wage_reduction,unemp_after_ra,unempwage,unempwage_basis,\
            children_under3,children_under7,children_under18,unemp_benefit_left,alkanut_ansiosidonnainen,toe58,\
            ove_paid,kassanjasenyys,kansanelake,tyoelake_maksussa,\
            main_pt_action,main_paid_wage,main_basis_wage,main_life_left,main_until_disab,\
            main_until_student,main_until_outsider,main_karenssia_jaljella,main_humancapital,main_prefnoise\
             = self.get_initial_state(puoliso)

        self.main_dis_wage5y=0
        self.spouse_dis_wage5y=0

        spouse_empstate,spouse_g,spouse_pension,spouse_old_paid_wage,_,spouse_time_in_state,puoliso_paid_pension,puoliso_pink,puoliso_toe,\
            puoliso_toekesto,puoliso_tyohist,puoliso_next_wage,\
            puoliso_used_unemp_benefit,spouse_wage_reduction,puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,\
            _,_,_,puoliso_unemp_benefit_left,puoliso_alkanut_ansiosidonnainen,puoliso_toe58,\
            puoliso_ove_paid,puoliso_kassanjasenyys,spouse_kansanelake,spouse_tyoelake_maksussa,\
            spouse_pt_action,spouse_paid_wage,spouse_basis_wage,spouse_life_left,spouse_until_disab,\
            spouse_until_student,spouse_until_outsider,spouse_karenssia_jaljella,spouse_humancapital,spouse_prefnoise\
             = self.get_initial_state(puoliso,is_spouse=True,main_g=group) # init_g=group)

        until_child = self.comp_until_birth(spouse_g,age,children_under18,initial=True)
        time_to_marriage,time_to_divorce = self.comp_time_to_marriage(puoliso,age,group,spouse_g)

        # tarvitseeko alkutilassa laskea muita tietoja uusiksi? ei kait

        if self.plotdebug:
            print(f'emp {employment_state} g {group} old_wage {old_wage} next_wage {next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'emp {spouse_empstate} g {spouse_g} old_wage {spouse_old_paid_wage} next_wage {puoliso_next_wage} age {age} kassanjäsen {kassanjasenyys}')
            print(f'main lf {main_life_left} years; ud {main_until_disab} y')
            print(f'spouse lf {spouse_life_left} years; ud {spouse_until_disab} y')
            print(f'until child {until_child} until marriage {time_to_marriage} until divorce {time_to_divorce}')

        self.pt_actions = (main_pt_action,spouse_pt_action)
        self.state = self.states.state_encode(employment_state,group,spouse_g,pension,old_wage,age,
                                       time_in_state,tyoelake_maksussa,pink,toe,toekesto,tyohist,next_wage,
                                       used_unemp_benefit,wage_reduction,unemp_after_ra,
                                       unempwage,unempwage_basis,
                                       children_under3,children_under7,children_under18,
                                       unemp_benefit_left,alkanut_ansiosidonnainen,toe58,
                                       ove_paid,kassanjasenyys,
                                       puoliso,spouse_empstate,spouse_old_paid_wage,spouse_pension,
                                       spouse_wage_reduction,spouse_tyoelake_maksussa, puoliso_next_wage,
                                       puoliso_used_unemp_benefit,puoliso_unemp_benefit_left,
                                       puoliso_unemp_after_ra,
                                       puoliso_unempwage,puoliso_unempwage_basis,
                                       puoliso_alkanut_ansiosidonnainen,puoliso_toe58,puoliso_toe,
                                       puoliso_toekesto,puoliso_tyohist,spouse_time_in_state,
                                       puoliso_pink,puoliso_ove_paid,
                                       kansanelake,spouse_kansanelake,
                                       main_paid_wage,spouse_paid_wage,
                                       main_basis_wage,spouse_basis_wage,
                                       main_life_left,spouse_life_left,
                                       main_until_disab,spouse_until_disab,
                                       time_to_marriage,time_to_divorce,until_child,
                                       main_until_student,spouse_until_student,main_until_outsider,spouse_until_outsider,
                                       main_karenssia_jaljella,spouse_karenssia_jaljella,main_humancapital,spouse_humancapital,
                                       main_prefnoise,spouse_prefnoise)

    #############
    ### RENDER
    ##############

    # state_decode_dict-avaimet, joiden nimi ei ole muotoa main_X / puoliso_X
    RENDER_KEYS = {
        False: dict(emp='main_emp',g='main_g',old_wage='main_wage',tyoura='main_tyohist',
                    unemp_left='main_unemp_left',pink='main_pink',prefnoise='main_prefnoise'),
        True: dict(emp='puoliso_tila',g='spouse_g',old_wage='puoliso_old_wage',tyoura='puoliso_tyoura',
                   unemp_left='puoliso_unemp_benefit_left',pink='puoliso_pinkslip',prefnoise='spouse_prefnoise'),
    }

    def render(self,mode: str='human',close:bool =False,done:bool =False,reward: Optional[float] =None,netto: Optional[float] =None,render_omat: bool=False,
                render_puoliso: bool=True,benq: Optional[dict] =None,netto_omat: Optional[float] =None,netto_puoliso: Optional[float] =None,p: Optional[np.ndarray] =None):
        '''
        Tulostus-rutiini: yksi rivi kummallekin henkilölle tilasta p (oletuksena nykyinen tila)
        '''
        d = self.states.state_decode_dict(self.state if p is None else p)

        if render_omat:
            print(self.render_person(d,spouse=False,reward=reward,netto=netto_omat))
        if render_puoliso:
            print(self.render_person(d,spouse=True,reward=reward,netto=netto_puoliso))
        if done:
            print('-'*103)

    def render_person(self,d: dict,spouse: bool,reward: Optional[float]=None,netto: Optional[float]=None) -> str:
        '''
        Yhden henkilön tilarivi state_decode_dict:n tuloksesta
        '''
        keys = self.RENDER_KEYS[spouse]
        prefix = 'puoliso_' if spouse else 'main_'
        def v(name):
            return d[keys[name]] if name in keys else d[prefix+name]

        emp = v('emp')
        other_emp = d['main_emp'] if spouse else d['puoliso_tila']
        pt_act = self.pt_actions[int(spouse)]
        next_paid_wage,pt_factor,_ = self.get_paid_wage(v('next_wage'),emp,pt_act,v('paid_wage'),v('time_in_state'))
        kappa = self.log_get_kappa(d['age'],v('g'),emp,v('pink'),pt_factor,d['children_under3'],d['children_under7'],d['puoliso'],other_emp,v('prefnoise'))

        if emp in {0,1,4,5,6,7,10,13,14}:
            var = f' wb {v("basis_wage"):.0f}'
        elif emp in {2,3,8,9}:
            var = f' pd_k {v("kansanelake"):.0f}'
        else:
            var = ''

        dead = '*' if emp==15 else ''
        married = '+' if d['puoliso'] else ''
        kassassa = '+' if d['kassanjasen'] else '-'
        who = 's' if spouse else 'm'

        out = f'{dead}{who}{married} {emp:2d} g {v("g"):d} a {d["age"]:.2f}'+\
            f' w {v("old_wage"):.0f} ({v("paid_wage"):.0f}) nw {v("next_wage"):.0f} ({next_paid_wage:.0f} #{pt_act:d})'+\
            f' red {v("wage_reduction"):.2f} tis {v("time_in_state"):.2f} kr {v("karenssia_jaljella"):.2f}'+\
            f' pen {v("pension"):.0f} pd_e {v("tyoelake_maksussa"):.0f}{var} ueb {v("used_unemp_benefit"):.2f}'+\
            f' toe {v("toe"):.2f}({v("toe58"):d}){kassassa} tk {v("toekesto"):.2f} ura {v("tyoura"):.2f}'+\
            f' uew {v("unempwage"):.0f} (b {v("unempwage_basis"):.0f}) ult {v("unemp_left"):.2f}'+\
            f' aa {v("alkanut_ansiosidonnainen"):d} ove {v("ove_paid"):d}'+\
            f' pk {v("pink"):d} hc {v("humancapital"):.1f} lf {v("life_left"):.1f} k {kappa:.2f}'

        if spouse:
            out += f' c{d["children_under3"]}/{d["children_under7"]}/{d["children_under18"]}'
        #if self.include_preferencenoise:
        out += f' pn {v("prefnoise"):.2f}'
        if reward is not None:
            out += f' r {reward:.4f}'
        if netto is not None:
            out += f' n {netto:.0f}'

        return out

    LLM_STATES = {0:'ansiosidonnainen työttömyys',1:'kokoaikatyö',2:'vanhuuseläke',3:'työkyvyttömyyseläke',4:'työttömyysputki',
                  5:'äitiysvapaa',6:'isyysvapaa',7:'kotihoidontuki',8:'vanhuuseläke ja osa-aikatyö',9:'vanhuuseläke ja kokoaikatyö',
                  10:'osa-aikatyö',11:'työvoiman ulkopuolella',12:'opiskelu',13:'työmarkkinatuki',14:'sairauspäiväraha',15:'kuollut'}

    def llm_actions(self,emp: int,g: int,age: float,children_under3: int,time_in_state: float,until_student: float,until_outsider: float,ove_paid: bool) -> dict:
        '''
        Tilassa emp käytettävissä olevat toiminnot: {koodi: (seuraava tila, kuvaus)}, sama järjestys kuin map_stays-funktioilla.
        Tila -1 tarkoittaa nykyisen tilan jatkumista. Tyhjä, jos valinta ei vaikuta tällä askeleella.
        '''
        ret = age >= self.min_retirementage
        small = children_under3 > 0
        ove = not ove_paid and age >= self.min_ove_age
        def s(state,text=None):
            return (state,text if text is not None else self.LLM_STATES[state])
        offer = ' (ei varma)'
        stay = (-1,'jatka nykyisessä tilassa')
        unemp = s(2) if ret else s(0,'työttömäksi') # kuten move_to_unemp

        if emp in {0,4,13}:
            if age >= self.max_unemploymentbenefitage:
                return {}
            acts = {0:stay,1:s(1,'hae kokoaikatyötä'+offer),3:s(10,'hae osa-aikatyötä'+offer)}
            if ret:
                acts[4] = s(8,'vanhuuseläke ja osa-aikatyö'+offer)
            if ret if emp!=4 else age >= self.min_retirementage_putki:
                acts[2] = s(2)
            elif small and emp!=4:
                acts[2] = s(7,'kotihoidontuki'+offer)
            elif ove and emp!=0:
                acts[2] = (-1,'jatka nykyisessä tilassa ja ota osittainen varhennettu vanhuuseläke'+offer)
            return acts
        if emp in {1,10}:
            acts = {0:stay}
            if not ret: # move_to_unemp vie alimman eläkeiän jälkeen eläkkeelle
                acts[1] = s(0,'irtisanoudu työttömäksi')
            acts[3] = s(10) if emp==1 else s(1,'siirry kokoaikatyöhön'+offer)
            if ret:
                acts[2] = s(2)
                acts[4] = s(9) if emp==1 else s(8)
            else:
                if small:
                    acts[2] = s(7)
                if ove:
                    acts[4] = (-1,'jatka työssä ja ota osittainen varhennettu vanhuuseläke')
            return acts
        if emp==2:
            if not ret:
                return {}
            return {0:stay,1:s(8,'palaa osa-aikatyöhön eläkkeen ohella'+offer),3:s(9,'palaa kokoaikatyöhön eläkkeen ohella'+offer)}
        if emp in {5,6}:
            kesto = self.aitiysvapaa_kesto if emp==5 else self.isyysvapaa_kesto
            if time_in_state < kesto:
                return {}
            return {0:unemp,1:s(1),2:s(7),4:s(10)}
        if emp==7:
            acts = {1:unemp,2:s(1),3:s(10)}
            if time_in_state <= self.kht_kesto and small:
                acts[0] = stay
            return acts
        if emp==8:
            return {0:stay,1:s(2,'lopeta työ, jää kokonaan eläkkeelle'),2:s(9,'siirry kokoaikatyöhön'+offer)}
        if emp==9:
            return {0:stay,1:s(8,'siirry osa-aikatyöhön'),3:s(2,'lopeta työ, jää kokonaan eläkkeelle')}
        if emp==11:
            if age >= 75 or until_outsider > 0.0:
                return {}
            if age >= self.min_retirementage-1.0:
                return {0:s(2,'vanhuuseläke')}
            acts = {0:s(1,'hae kokoaikatyötä'+offer),2:unemp,4:s(10,'hae osa-aikatyötä'+offer)}
            if small:
                acts[3] = s(7)
            return acts
        if emp==12:
            if ret or (until_student > 0 and time_in_state < 10):
                return {}
            acts = {0:s(1,'hae kokoaikatyötä'+offer),2:unemp,3:s(10,'hae osa-aikatyötä'+offer)}
            if small:
                acts[1] = s(7)
            return acts
        if emp==14:
            if time_in_state < 1.0 or self.svpaivaraha_disabilityrate[int(age),g] >= 1.0:
                return {} # jakso jatkuu tai päättyy työkyvyttömyyseläkkeeseen
            acts = {0:s(1,'hae kokoaikatyötä'+offer),1:s(10,'hae osa-aikatyötä'+offer),2:unemp}
            if small:
                acts[3] = s(7)
            return acts
        return {} # työkyvyttömyyseläke, kuollut

    def render_llm(self,spouse: bool=False,p: Optional[np.ndarray]=None,netto: Optional[float]=None) -> str:
        '''
        Tiivis kuvaus henkilön tilanteesta ja valinnoista kielimallille, joka päättää seuraavan toiminnon.

        Mukana on vain se, minkä henkilö voi itse tietää: tilan satunnaisten tapahtumien
        laskurit (elinaika, työkyvyttömyys, avioliitto jne.) jätetään pois.
        Rahamäärät ovat euroa vuodessa ja ajat vuosina, yksi askel on self.timestep vuotta.
        '''
        d = self.states.state_decode_dict(self.state if p is None else p)
        keys = self.RENDER_KEYS[spouse]
        prefix = 'puoliso_' if spouse else 'main_'
        def v(name):
            return d[keys[name]] if name in keys else d[prefix+name]

        emp = v('emp')
        age = d['age']
        other_emp = d['main_emp'] if spouse else d['puoliso_tila']
        if emp==15:
            return 'Henkilö on kuollut. Ei valintoja.'

        pt_act = self.pt_actions[int(spouse)]
        lines = [f'{"Nainen" if v("g")>=3 else "Mies"}, {age:.2f} v, ura {v("tyoura"):.1f} v, ryhmä {v("g")%3}.']

        status = f'Tila: {self.LLM_STATES[emp]}, jatkunut {v("time_in_state"):.2f} v.'
        if emp in {1,8,9,10}:
            status += f' Työaika {40*self.parttime_actions[emp,pt_act]:.0f} h/vko, palkka {v("paid_wage"):.0f} €/v.'
        lines.append(status)

        if emp not in {2,3}:
            lines.append(f'Kokoaikatyön palkkataso nyt {v("next_wage"):.0f} €/v.')
        if emp in {0,4,13}:
            benefit = f'Työttömyys: ansiopäivärahaa jäljellä {v("unemp_left"):.2f} v, käytetty {v("used_unemp_benefit"):.2f} v, päivärahan perustepalkka {v("unempwage_basis"):.0f} €/v'
            if v('karenssia_jaljella') > 0:
                benefit += f', karenssia {v("karenssia_jaljella"):.2f} v'
            lines.append(benefit+'.')
        if emp < 15 and emp not in {2,3}:
            lines.append(f'Työssäoloehto {v("toe"):.2f} v, {"on" if d["kassanjasen"] else "ei"} työttömyyskassan jäsen.')

        pension = f'Eläke: kertynyt {v("pension"):.0f} €/v'
        if v('tyoelake_maksussa') > 0 or v('kansanelake') > 0:
            pension += f', maksussa työeläke {v("tyoelake_maksussa"):.0f} ja kansaneläke {v("kansanelake"):.0f} €/v'
        if v('ove_paid'):
            pension += ', osittainen varhennettu eläke otettu'
        lines.append(pension+f'. Vanhuuseläkeikä {self.min_retirementage:.2f}–{self.max_retirementage:.0f} v.')

        lines.append(f'Lapsia: alle 3 v {d["children_under3"]}, alle 7 v {d["children_under7"]}, alle 18 v {d["children_under18"]}.')
        if d['puoliso']:
            other_wage = d['main_paid_wage'] if spouse else d['puoliso_paid_wage']
            lines.append(f'Puoliso: {self.LLM_STATES[other_emp]}, palkka {other_wage:.0f} €/v.')
        else:
            lines.append('Ei puolisoa.')
        if netto is not None:
            lines.append(f'Oma nettotulo {netto:.0f} €/v.')
        lines.append(f'Työn mieluisuus {v("prefnoise"):+.2f} (positiivinen: keskimääräistä mieluisampaa).')

        acts = self.llm_actions(emp,v('g'),age,d['children_under3'],v('time_in_state'),v('until_student'),v('until_outsider'),v('ove_paid'))
        if not acts:
            lines.append('Toiminnot: ei valintaa tällä askeleella.')
            return '\n'.join(lines)
        lines.append('Toiminnot: '+'; '.join(f'{code}={acts[code][1]}' for code in sorted(acts))+'.')
        if emp in {1,8,9,10}:
            hours = '; '.join(f'{k}={40*self.parttime_actions[emp,k]:.0f} h' for k in range(self.n_parttime_action))
            lines.append(f'Työaika, jos jatkat tässä tilassa: {hours}.')
        if any(act[0] in {1,8,9,10} and act[0]!=emp for act in acts.values()):
            lines.append(f'Uudessa työssä työaika on aluksi {40*self.parttime_actions[1,self.default_pt_action]:.0f} h (kokoaika) tai {40*self.parttime_actions[10,self.default_pt_action]:.0f} h (osa-aika).')
        return '\n'.join(lines)

    def __str__(self):
        '''
        Nykyinen tila samassa muodossa kuin render
        '''
        d = self.states.state_decode_dict(self.state)
        return 'omat: '+self.render_person(d,spouse=False)+'\npuoliso: '+self.render_person(d,spouse=True)

    def close(self):
        '''
        Ei käytässä
        '''

        self.infostate = None

        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def explain(self):
        '''
        Tulosta laskennan parametrit
        '''
        print('Parameters of life cycle:\ntimestep {}\ngamma {} ({} per anno)\nmin_age {}\nmax_age {}\nmin_retirementage {}\n'.format(self.timestep,self.gamma,self.gamma**(1.0/self.timestep),self.min_age,self.max_age,self.min_retirementage)+\
            f'max_retirementage {self.max_retirementage}\nansiopvraha_kesto300 {self.ansiopvraha_kesto300}\nansiopvraha_kesto400 {self.ansiopvraha_kesto400}\nansiopvraha_kesto500 {self.ansiopvraha_kesto500}\nansiopvraha_toe {self.ansiopvraha_toe}\n'+\
            f'karenssi_kesto {self.karenssi_kesto}\nmortality {self.include_mort}\nrandomness {self.randomness}\n'+\
            f'include_putki {self.include_putki}\ninclude_pinkslip {self.include_pinkslip}\n'+\
            f'perustulo {self.perustulo}\nsigma_reduction {self.use_sigma_reduction}\nplotdebug {self.plotdebug}\n'+\
            f'additional_tyel_premium {self.additional_tyel_premium}\nscale_tyel_accrual {self.scale_tyel_accrual}\ninclude_ove {self.include_ove}\n'+\
            f'unemp_limit_reemp {self.unemp_limit_reemp}\nmin_salary {self.min_salary}\n')

    def unempright_left(self,emp: int,tis: float,bu: float,ika: float,tyohistoria: float):
        '''
        Tilastointia varten lasketaan jäljellä olevat ansiosidonnaiset työttämyysturvapäivät
        '''
        if ika >= self.minage_500 and tyohistoria >= self.tyohistoria_vaatimus500:
            kesto = self.apvkesto500 #ansiopvraha_kesto500
        elif tyohistoria >= self.tyohistoria_vaatimus:
            kesto = self.apvkesto400 #ansiopvraha_kesto400
        else:
            kesto = self.apvkesto300 #ansiopvraha_kesto300

        #kesto=kesto/(12*21.5)
        #if irtisanottu<1 and time_in_state<self.karenssi_kesto: # karenssi, jos ei irtisanottu

        if emp==13:
            return tis
        else:
            return kesto-bu

    ###############################################
    ###
    ###    INFOSTATE
    ###
    ###############################################

    def init_inforate(self):
        self.kassanjasenyys_joinrate,self.kassanjasenyys_rate = self.rates.get_kassanjasenyys_rate_v11()

    def init_infostate(self,lapsia: int=0,lasten_iat=np.zeros(15),lapsia_paivakodissa: int=0,age: int=18,spouse:bool =False):
        '''
        Alustaa infostate-dictorionaryn
        Siihen talletetaan tieto aiemmista tiloista, joiden avulla lasketaan statistiikkoja
        '''
        self.infostate={}
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_basiswage = self.infostate_vocabulary(is_spouse=False)

        self.infostate[states] = np.zeros(self.n_time)-1
        self.infostate[palkka] = np.zeros(self.n_time)-1
        self.infostate[voc_unempbasis] = np.zeros(self.n_time)-1
        self.infostate[member] = np.zeros(self.n_time,dtype=np.int8)
        self.infostate[latest] = 0
        self.infostate['children_n'] = 0
        self.infostate['children_date'] = np.zeros(15)
        self.infostate[enimaika] = 0
        self.infostate[voc_basiswage] = np.zeros(self.n_time)-1

        states,latest,enimaika,palkka,voc_unempbasis,member,voc_basiswage = self.infostate_vocabulary(is_spouse=True)
        self.infostate[states] = np.zeros(self.n_time)-1
        self.infostate[palkka] = np.zeros(self.n_time)-1
        self.infostate[voc_unempbasis] = np.zeros(self.n_time)-1
        self.infostate[member] = np.zeros(self.n_time,dtype=np.int8)
        self.infostate[latest] = 0
        self.infostate[enimaika] = 0
        self.infostate[voc_basiswage] = np.zeros(self.n_time)-1
        self.set_kassanjasenyys(0)

        #sattuma = random.uniform(0,1)
        #t=round((age-self.min_age)/self.timestep)

        #if sattuma<self.kassanjasenyys_rate[t]:
        #    self.set_kassanjasenyys(1)
        #else:
        #    self.set_kassanjasenyys(0) 

    def infostate_add_child(self,age: float):
        if self.infostate['children_n']<14:
            self.infostate['children_date'][self.infostate['children_n']] = age
            self.infostate['children_n'] = self.infostate['children_n']+1

    def infostate_set_enimmaisaika(self,age: float,is_spouse:bool =False):
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)
        t = round((age-self.min_age)/self.timestep)
        self.infostate[enimaika] = t

    def update_infostate(self,t: float,state: int,paid_wage: float,basiswage: float,unempbasis: float,is_spouse:bool =False):
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        self.infostate[states][t] = state
        self.infostate[latest] = int(t)
        self.infostate[voc_unempbasis][t] = unempbasis
        self.infostate[member][t] = self.infostate['kassanjasen']
        if state in {1,10}:
            self.infostate[palkka][t] = paid_wage
        elif state in {5,6,14}:
            self.infostate[palkka][t] = basiswage
            self.infostate[voc_wagebasis][t] = basiswage
        else:
            self.infostate[palkka][t] = 0

    def render_infostate(self):
        print('states {}'.format(self.infostate['states']))

    def get_kassanjasenyys(self):
        return bool(self.infostate['kassanjasen'])

    def set_kassanjasenyys(self,value: int):
        self.infostate['kassanjasen'] = value

    def infostate_kassanjasenyys_update(self,age: float,empstate: int):
        if self.infostate['kassanjasen']<1 and age<45:
            if empstate in {0,1,10}:
                if self.np_random.random() < 1.5*self.kassanjasenyys_joinrate[self.map_age(age)] and self.randomness:
                    self.set_kassanjasenyys(1)
            else:
                if self.np_random.random() < 0.1*self.kassanjasenyys_joinrate[self.map_age(age)] and self.randomness:
                    self.set_kassanjasenyys(1)

    def comp_toe_wage_nykytila(self,is_spouse:bool =False):
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)
        lstate=round(self.infostate[states][self.infostate[latest]])
        toes=0
        wage=0
        n_toe=int(np.floor(self.max_toe/self.timestep))
        emp_states={1,10}
        unemp_states={0,4}
        accepted_states={5,6,7,12,14}
        ret_states={2,3,8,9}

        if self.infostate['kassanjasen']>0:
            if lstate not in ret_states:
                if lstate in accepted_states: 
                    # laskee, onko ollut riittävä toe ansiosidonnaiseen, ei onko päiviä jäljellä
                    t2 = self.infostate[latest]
                    nt=0
                    while nt<n_toe and t2>=0:
                        emps = self.infostate[states][t2]
                        if self.infostate[member][t2]<1:
                            nt=nt+1
                        elif emps in accepted_states:
                            pass
                        elif emps in emp_states:
                            w = self.infostate[palkka][t2]
                            if w>self.min_toewage:
                                toes += self.timestep
                                wage += w*self.timestep
                            #elif self.include_halftoe and w>self.min_halftoewage: # and emps==10:
                            #    toes+=0.5*self.timestep
                            #    wage+=w*self.timestep
                            nt=nt+1
                        #elif emps in unemp_states:
                        #    nt=nt+1
                        else:
                            nt=nt+1
                        t2=t2-1
                else:
                    # laskee, onko toe täyttynyt viimeisimmän ansiosidonnaisen alkamisen jälkeen
                    t2 = self.infostate[latest]
                    nt=0
                    t0 = self.infostate[enimaika]
                    while nt<n_toe and t2>=t0:
                        emps = self.infostate[states][t2]
                        if self.infostate[member][t2]<1:
                            nt=nt+1
                        elif emps in accepted_states:
                            pass
                        elif emps in emp_states:
                            w = self.infostate[palkka][t2]
                            if w > self.min_toewage:
                                toes += self.timestep
                                wage+=w*self.timestep
                            #elif self.include_halftoe and w>self.min_halftoewage: # and emps==10:
                            #    toes+=0.5*self.timestep
                            #    wage+=w*self.timestep
                            nt=nt+1
                        #elif emps in unemp_states:
                        #    nt=nt+1
                        else:
                            nt=nt+1
                        t2=t2-1
                if toes >= self.ansiopvraha_toe and toes>0:
                    wage=wage/toes
                else:
                    wage=0
        else:
            wage=0
            toes=0

        toekesto=toes

        return toes,toekesto,wage

    def comp_toe_wage_porrastus(self,is_spouse:bool =False):
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)
        lstate=round(self.infostate[states][self.infostate[latest]])
        toes=0
        toekesto=0
        wage=0
        n_toe=int(np.floor(self.max_toe/self.timestep))
        emp_states={1,10}
        unemp_states={0,4}
        #family_states={5,6,7,14}
        accepted_states={5,6,7,12,14}
        ret_states={2,3,8,9}

        if self.infostate['kassanjasen']>0 and lstate not in ret_states:
            # laskee, onko toe täyttynyt viimeisimmän ansiosidonnaisen alkamisen jälkeen
            t2 = self.infostate[latest]
            nt=0
            t0 = self.infostate[enimaika]
            while nt<n_toe and t2>=t0:
                emps = self.infostate[states][t2]
                if self.infostate[member][t2]<1:
                    nt=nt+1
                elif emps in accepted_states:
                    pass
                elif emps in emp_states:
                    w = self.infostate[palkka][t2]
                    if w>self.min_toewage:
                        toes += self.timestep
                    elif self.include_halftoe and w>self.min_halftoewage: # and emps==10:
                        toes+=0.5*self.timestep
                    nt=nt+1
                #elif emps in unemp_states:
                #    nt=nt+1
                else:
                    nt=nt+1
                t2=t2-1

            # laskee, onko ollut riittävä toe ansiosidonnaiseen, ei onko päiviä jäljellä
            t2 = self.infostate[latest]
            nt=0
            while nt<n_toe and t2>=0:
                emps = self.infostate[states][t2]
                if self.infostate[member][t2]<1:
                    nt=nt+1
                elif emps in accepted_states:
                    pass
                elif emps in emp_states:
                    w = self.infostate[palkka][t2]
                    if w>self.min_toewage:
                        toekesto += self.timestep
                        wage += w*self.timestep
                    elif self.include_halftoe and w>self.min_halftoewage: # and emps==10:
                        toekesto += 0.5*self.timestep
                        wage += w*self.timestep
                    nt=nt+1
                elif emps in unemp_states:
                    nt=nt+1
                else:
                    nt=nt+1
                t2=t2-1

            if toekesto >= self.ansiopvraha_toe and toekesto>0:
                wage=wage/toekesto
            else:
                wage=0

            if lstate in accepted_states: #family_states:
                toes=toekesto
        else:
            wage=0
            toes=0
            toekesto=0

        return toes,toekesto,wage
    
    # def comp_studenttime(self,is_spouse:bool =False):
    #     states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)
    #     studenttime = 0
    #     student_states={12}

    #     # laskee, onko toe täyttynyt viimeisimmän ansiosidonnaisen alkamisen jälkeen
    #     t2 = self.infostate[latest]
    #     t_student = 4.0
    #     n_student = int(np.floor(t_student/self.timestep))
    #     nt = 0
    #     while nt < n_student and t2 >= 0:
    #         emps = self.infostate[states][t2]
    #         if emps in student_states:
    #             studenttime += self.timestep
    #         else:
    #             nt=nt+1
    #         t2=t2-1        

    #     return studenttime

    def comp_infostats(self,age: float,is_spouse:bool=False):
        # laske työssäoloehto tarkasti
        # laske työttömyysturvaan vaikuttavat lasten määrät

        toes,toekesto,wage = self.comp_toe_wage(is_spouse=is_spouse)

        children_under18=0
        children_under7=0
        children_under3=0
        # tässä <=, koska halutaan että koko ikä 0-3, 0-7 tai 0-18 huomioidaan
        for k in range(self.infostate['children_n']):
            c_age = age-self.infostate['children_date'][k]
            if c_age <= 18:
                children_under18 += 1
                if c_age <= 7:
                    children_under7 += 1
                    if c_age <= 3:
                        children_under3 += 1

        return toes,toekesto,wage,children_under3,children_under7,children_under18

    def infostate_print_ages(self,age):
        toes,toekesto,wage,c3,c7,c18 = self.comp_infostats(age)
        if self.infostate['children_n']>0:
            first = True
            for k in range(self.infostate['children_n']):
                c_age = age-self.infostate['children_date'][k]
                if c_age<=20:
                    if first:
                        print(f'age {age:.2f} child {k}/{self.infostate["children_n"]}: age {c_age:.2f} c3: {c3} c7: {c7} c18: {c18}')
                        first = False
                    else:
                        print(f'age {age:.2f} child {k}/{self.infostate["children_n"]}: age {c_age:.2f}')

    def infostate_comp_5y_ave_wage(self,is_spouse:bool =False,render:bool =False):
        emp_states={1,10}
        unemp_states={0,4}
        family_states={5,6}
        muu_states={7,12,13}
        sv_state={14}

        states,latest,enimaika,voc_wage,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        lstate=round(self.infostate[latest])+1
        n=int(np.ceil(5/self.timestep))
        wage_ave = 0
        sum_of_wage = 0
        for x in range(lstate-n,lstate):
            if x<0:
                pass
            else:
                empstate = self.infostate[states][x]
                if empstate in emp_states:
                    value = self.infostate[voc_wage][x]
                    w=value
                elif empstate in family_states:
                    value=1.17*self.infostate[voc_wagebasis][x] # FIXME!
                    w=0
                elif empstate in sv_state:
                    value=0.62*self.infostate[voc_wagebasis][x] # FIXME!
                    w=0
                elif empstate in unemp_states:
                    value=0.75*self.infostate[voc_unempbasis][x]
                    w=0
                elif empstate in muu_states:
                    value = self.disabbasis_tmtuki
                    w=0
                else:
                    value=0
                    w=0

                if render:
                    print(f'{empstate}: {value:.2f}')

                wage_ave += value*self.timestep/5
                sum_of_wage += w*self.timestep

        return wage_ave,sum_of_wage

    def infostate_comp_svpaivaraha_1v(self,is_spouse:bool =False,render:bool =False):
        emp_states={1,10}
        unemp_states={0,4}
        family_states={5,6}
        muu_states={7,12,13}
        sv_states={14}

        states,latest,enimaika,voc_wage,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        lstate=round(self.infostate[latest])+1
        n=int(np.ceil(1/self.timestep))
        wage=0
        truewage=0
        for x in range(lstate-n,lstate):
            if x<0:
                pass
            else:
                empstate = self.infostate[states][x]
                if empstate in emp_states:
                    value = self.infostate[voc_wage][x]
                    w=value
                elif empstate in family_states:
                    value = self.infostate[voc_wagebasis][x] # FIXME!
                    w=0
                elif empstate in muu_states:
                    value = self.disabbasis_tmtuki
                    w=0
                elif empstate in sv_states:
                    value = self.infostate[voc_wagebasis][x] # FIXME!
                    w=0
                elif empstate in unemp_states:
                    value = self.infostate[voc_unempbasis][x]
                    w=0
                else:
                    value=0
                    w=0

                if render:
                    print(f'{empstate}: {value:.2f}')

                wage += value*self.timestep
                #truewage += w*self.timestep

        return wage#,truewage

    def infostate_can_have_children(self,age: float):
        children_under1=0
        for k in range(self.infostate['children_n']):
            if age-self.infostate['children_date'][k] < 1.0:
                children_under1=1
                break

        if children_under1>0:
            return False
        else:
            return True

    def infostate_vocabulary(self,is_spouse:bool =False):
        if is_spouse:
            states='spouse_states'
            latest='spouse_latest'
            enimaika='spouse_enimmaisaika_alkaa'
            palkka='spouse_wage'
            unempbasis='spouse_unempbasis'
            wagebasis='spouse_wagebasis'
            jasen='spouse_unempmember'
        else:
            states='main_states'
            latest='main_latest'
            enimaika='main_enimmaisaika_alkaa'
            palkka='main_wage'
            unempbasis='main_unempbasis'
            wagebasis='main_wagebasis'
            jasen='main_unempmember'

        return states,latest,enimaika,palkka,unempbasis,jasen,wagebasis

    def infostate_check_aareset(self,age,is_spouse:bool =False):
        '''
        Tarkasta, onko edellisestä uudelleenmäärittelystä alle vuosi aikaa
        '''
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        t = round((age-self.min_age)/self.timestep)
        ed_t = self.infostate[enimaika]
        if (t-ed_t)*self.timestep < 1.0: 
            return True
        else:
            return False

    def comp_oldtoe(self,is_spouse:bool =False):
        '''
        laske työttämyysjaksoa edeltävä työssäoloehto tarkasti
        '''
        toes=0
        n_toe=int(np.floor(self.max_toe/self.timestep))
        emp_states={1,10}
        unemp_states={0,4,13}
        family_states={5,6,7,12,14}
        ret_states={2,3,8,9}
        wage=0

        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        lstate=round(self.infostate[states][self.infostate[latest]])

        nt=0
        t2=max(0,self.infostate[enimaika]-1)
        emp_states={1,10}
        unemp_states={0,4}
        family_states={5,6,7,12,14}
        while nt<n_toe and t2>=0:
            emps = self.infostate[states][t2]
            #if printti:
            #    print('emps {} t2 {} toes {}'.format(emps,t2,toes))
            if emps in family_states:
                pass
            elif emps in emp_states:
                if self.infostate[palkka][t2]>self.min_toewage:
                    toes += self.timestep
                elif self.include_halftoe and self.infostate[palkka][t2] >= self.min_halftoewage: # and emps==10:
                    toes+=0.5*self.timestep
                nt=nt+1
            elif emps in unemp_states:
                nt=nt+1
            else:
                nt=nt+1
            t2=t2-1

        return toes

    def comp_svperuste(self,printti:bool=False,is_spouse:bool=False):
        '''
        laske sairauspäivärahan perustepalkka
        '''
        toes=0
        n_svp=int(np.floor(1/self.timestep))
        emp_states={1,10}
        unemp_states={0,4,13}
        family_states={5,6,7,14}
        ret_states={2,3,8,9}
        wage=0

        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        lstate=round(self.infostate[states][self.infostate[latest]])

        nt=0
        t2=max(0,self.infostate[enimaika]-1)
        emp_states={1,10}
        unemp_states={0,4}
        family_states={5,6,7,14}
        while nt<n_svp:
            emps = self.infostate[states][t2]
            if printti:
                print(f'emps {emps} t2 {t2} toes {toes}')
            if emps in family_states:
                pass
            elif emps in emp_states:
                if self.infostate[palkka][t2]:
                    toes += self.infostate[palkka][t2]
                nt=nt+1
            elif emps in unemp_states:
                if self.infostate[palkka][t2]:
                    toes += self.infostate[palkka][t2]
                nt=nt+1
            else:
                nt=nt+1
            t2=t2-1

        return toes

    def check_toe58(self,age: float,tyoura: float,is_spouse:bool =False) -> bool:
        '''
        laske työttämyysjaksoa edeltävä työssäoloehto tarkasti
        58-vuotiainen erikoissääntö
        '''
        states,latest,enimaika,palkka,voc_unempbasis,member,voc_wagebasis = self.infostate_vocabulary(is_spouse=is_spouse)

        toes=0
        n_toe=int(np.floor(self.max_toe/self.timestep))
        emp_states={1,10}
        unemp_states={0,4}
        family_states={5,6,7,12,14}
        ret_states={2,3,8,9}
        lstate=round(self.infostate[states][self.infostate[latest]])

        if age<self.minage_500 or lstate in ret_states or self.infostate['kassanjasen']<1:
            return 0

        t = self.map_age(age)
        t58 = self.map_age(58)

        #if lstate!=0:
        #    return 0

        nt=0
        if lstate in unemp_states:
            t2=max(0,self.infostate[enimaika]-1)
        else:
            t2=max(0,self.infostate[latest])

        while nt<n_toe and nt<t-t58 and t2>=0:
            emps = self.infostate[states][t2]
            if emps in family_states:
                pass
            elif emps in emp_states:
                if self.infostate[palkka][t2]>self.min_toewage:
                    toes += self.timestep
                elif self.include_halftoe and self.infostate[palkka][t2] >= self.min_halftoewage: # and emps==10:
                    toes+=0.5*self.timestep
                nt=nt+1
            else:
                nt=nt+1
            t2=t2-1

        if self.tyossaoloehto(toes,tyoura,age) and tyoura >= self.tyohistoria_vaatimus500:
            return True
        else:
            return False

    ###############################################

    def test_swap(self,minage: float=18,maxage: float=70,n: int=100):
        r = self.randomness
        self.randomness=False
        self.silent=True

        print('**** Test swap')

        for k in range(n):
            self.plotdebug=False
            self.reset()
            self.plotdebug=True
            self.steps_beyond_done=None
            vec0 = self.states.random_init_state(minage=minage,maxage=maxage)
            self.state=vec0
            action0=self.np_random.integers(0,self.n_actions)
            action1=self.np_random.integers(0,self.n_actions)
            ptaction0=self.np_random.integers(0,3)
            ptaction1=self.np_random.integers(0,3)
            a=np.array([action0,action1,ptaction0,ptaction1])
            print(a)
            _,r0,_,_,q0 = self.step(a)

            vec1 = self.states.swap_spouses(vec0)
            a=np.array([action1,action0,ptaction1,ptaction0])

            self.state=vec1
            self.steps_beyond_done=None
            _,r1,_,_,q1 = self.step(a)

            if not math.isclose(r0,r1):
                self.render(render_omat=True,render_puoliso=True)
                print('!!!! ERROR in swap, rewards not identical:')
                print(r0,r1)

            vec2 = self.states.swap_spouses(vec1)
            self.states.check_state_vec(vec0,vec2)
            if not math.isclose(r0,r1):
                self.render(render_omat=True,render_puoliso=True)
                crosscheck_print(q0,q1)
                print('\n----------')

        print('**** End swap')
        self.randomness=r

    #########################
    ### STATE ROUTINES
    #########################

    def get_minimal(self):
        return False

    def get_timestep(self):
        return self.timestep

    def get_statenames(self):
        return ['Unemployed, earnings-related','Employed','Retired','Disabled','Unemployed, pipe','Motherleave','Fatherleave','Home care support','Retired, part-time work',
                'Retired, full-time work','Part-time word','Outsider','Student','Uneemployed, basic','Sickleave','Deceiced']

    def dim_action(self,state):
        emp,g,pension,raw_wage,age,time_in_state,paid_pension,pink,toe,toekesto,tyohist,used_unemp_benefit,\
            wage_red,unemp_after_ra,unempwage,unempwage_basis,prefnoise,spouse_prefnoise,c3,c7,c18,\
            unemp_left,oikeus,toe58,ove_paid,jasen,\
            puoliso,puoliso_tila,spouse_g,puoliso_old_wage,spouse_pension,\
            spouse_wage_reduction,puoliso_paid_pension,puoliso_next_wage,\
            puoliso_used_unemp_benefit,puoliso_unemp_benefit_left,\
            puoliso_unemp_after_ra,puoliso_unempwage,puoliso_unempwage_basis,\
            puoliso_alkanut_ansiosidonnainen,puoliso_toe58,puoliso_toe,\
            puoliso_toekesto,puoliso_tyohist,spouse_time_in_state,puoliso_pink,puoliso_ove_paid,\
            kansanelake,spouse_kansanelake,tyoelake_maksussa,spouse_tyoelake_maksussa,\
            next_wage,main_paid_wage,spouse_paid_wage,main_wage_basis,spouse_wage_basis,\
            main_life_left,spouse_life_left,\
            main_until_disab,spouse_until_disab,time_to_marriage,time_to_divorce,until_child,\
            main_until_student,spouse_until_student,\
            main_until_outsider,spouse_until_outsider,\
            main_karenssia_jaljella,spouse_karenssia_jaljella,\
            _,_\
                 = self.states.state_decode(state)     

        if emp in set([1,8,9,10]):
            n_acts=4
            n_pt_acts=3
        else:
            n_acts=4
            n_pt_acts=1

        if puoliso_tila in set([1,8,9,10]):
            n_sp_acts=4
            n_sp_pt_acts=3
        else:
            n_sp_acts=4
            n_sp_pt_acts=1

        return (n_acts,n_sp_acts,n_pt_acts,n_sp_pt_acts)

    def set_state(self,state):
        self.state=state

    def get_state(self):
        return self.state

    def get_retirementage(self) -> float:
        return self.min_retirementage

    def get_n_states(self):
        '''
        returns number of the employment state & number of actions
        '''
        return self.n_empl,[self.n_actions,3,self.n_actions,3]

    def get_lc_maxage(self) -> float:
        '''
        returns the version of life-cycle model's episodestate used
        '''
        return self.max_age

    def get_lc_version(self) -> int:
        '''
        returns the version of life-cycle model's episodestate used
        '''
        return 12

    def get_lc_twoperson(self) -> bool:
        '''
        tells whether state space represent one or two persons
        '''
        return True

    def get_mortstate(self) -> int:
        return 15

    def get_actions(self,action):
        emp_action=int(action[0])
        spouse_action=int(action[1])

        if self.include_savings:
            emp_savaction=int(action[4])
            spouse_savaction=int(action[5])
        else:
            emp_savaction=0
            spouse_savaction=0

        if self.include_parttimeactions:
            main_pt_action=int(action[2])
            spouse_pt_action=int(action[3])
        else:
            main_pt_action=0
            spouse_pt_action=0

        return emp_action,emp_savaction,main_pt_action,spouse_action,spouse_savaction,spouse_pt_action