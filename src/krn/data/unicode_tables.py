import base64
import zlib
from enum import IntFlag, auto

import numpy as np

UNICODE_VERSION = "16.0.0"
PAGE_SHIFT = 8
MULTIPLE = 0x80000000


class CharacterType(IntFlag):
    """Bits of `class_pages`: the types of libcudf's `string_character_types` plus what `str.lower` needs.

    CASED is cased and not case-ignorable, which is what CPython's final sigma rule counts as cased.
    """

    ALPHA = auto()
    DECIMAL = auto()
    DIGIT = auto()
    NUMERIC = auto()
    SPACE = auto()
    CASED = auto()
    CASE_IGNORABLE = auto()
    ALNUM = ALPHA | DECIMAL | DIGIT | NUMERIC


def _array(dtype: str, text: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b85decode(text)), dtype).astype(dtype)


CLASS_INDEX = _array(
    "uint16",
    (
        "c-rlgiBpYH6u^IE$x@LuODcpUyJRWtSxXTmWM3n+*dsh!MaY(Y-@{+n`R;t)y!Ymtx2c(CI=?e#x!bw-p6|Ppc+E?G^MYr5X"
        "Ch5}A(<I`;1h|=VmTG$GoJ+U>$plBOSr^0mhql9JmCTHSi~9|#XsKil=0%*naTw5H)Xvgr;I&nxBSUw+PH>`TM{2PJv&7!J!"
        "Tx@y79X?X7}v!7(FZMvg3Wm9yE4`*DeQaU+c4bH8t+IS#*zRgTpDW*nWfP4gPYQ`<!7~5cdm5iur$zu%1VfE1RE8A&tq5ppo"
        "aKOJ62)xXfKvlSdt+InPYKvVf1QVk9eBNCqji5Xn5|GMLZyxi->Dj>BHV+$TTj_g>qK%?;~5=e$~0o-9sCG>)+phFITncT`4"
        "d57atBGA(7h!^qkID+e0;OEiWtjG~i=yyCIx?Q+lR;0G%hF40hih#f>J@61RvNz69UJ<$P<*)8r+?^A=*RB<uHy6yLf_XaWl"
        "LXW<R!@cy{LX|B6XRKjy2>CXJeUh!l7CHP^)|Xo3^Iif=L4ffR6h%=KMNt$*Q4~c{6h%>#zQuI@Xb}`eQTid>){NNF"
    ),
)

CLASS_PAGES = _array(
    "uint8",
    (
        "c-rk9SF)opO#XY!WOm*WHh+5zasNwg02jH-1p*lDZ1O^JQ?Vr562Jq40xmFGr~hae6Y28@){pJ`_Wczbfc#Lu6^zn<3b$r@k"
        "px6>a{-X({JhBfyLDgW;9~M$><!oE-=^_8BmL)a)rw#IiNgiyU8=20fraQ?cJ7JprQj#@*R2(jpLziK|AGTVEiH6FU&)(mH$"
        "wLy_Lkx5@F*0Bz7_rc1YSR<A3;%}{&TOzOZ{5`uTW*LzN~!?{wlfO3hzd^x^$T5najYdx8>sY*ZmzvQU2mR2Ze-OO!E6O3JT"
        "2IP!ZVCcqO%nm_5%gWOI9dKG2&EJ^PTu*DZFqa!ch~FFN`M0+|0@AbLqzTx7g4Hvz2AWAeVLC{B>-7Q%ZiZqX?4{lV4iy_y5"
        "DvNO{TIE^T?LwcAq0meSwDslhX3BORwEZNCbmmU0edl^&PN;qeC@0?8>z1?~K`zxN_6w&J?g2MOq&#=w%qI|>9$o8a5=KnJA"
        "c|<CKUv)tF-}ZRv?*i2pmo+y1Yu@PX-5FRkg^~#{pnr<7p}7C36$vtYv(|x%_4}m>kZualTSyccMXn!RCR9I5J`{W4Zsx>cc"
        "-{7dQ}o|R3L^nyjG`CO7h_>j07xfL51J<J%?nScQn-|Z0_a>0`p=c@mCMUt4GExcF+qZzH1&H#i_mJ3IA{!cvWQl-YWtQJQn"
        "vttM5xpLXA}ibJ{h}BqKt)qkkg97we(_>=19Ti*1DQHXfYV65#nMnOn+(@6JiAa9{uSXL37e-mPa{C>fvUI(CHJnW|u=Z>eD"
        "4EC=wpnr2as9eq6?sKBG`8hi;=Akh7F|US9)YR|8fdiJ4ftw^R3fsee$YHEcbPB3jW(?g6HHUp?bS8!yW=lHa0bVAvZAkuE6"
        "2u%zv~KFn5BEdjaBE{yVltqE$*Loi%wBwE;i#3`Q09Rw6Rjc1fTU`!}91i%*0fFh-71bsePV=W@;P0i3zZDiU)F*)M3zEnbg"
        ")AS404@J@@i^`;081%>VU0;j2=G1qIMXbDLh5#|NC98)1Km;`r2>Z(m)O4b8CFFC|ZzB25?3JhdP1}EY`FF+5f(P_}boUq{Q"
        "getb70^kDy9%fLRdw<|{k+?fR|ouum_X#p^B$pvT#^VJUl=6^OP+q7<x+w?fdcM&QRyTWTGk0z*qeck+Jy>OxSraAzsP(Jku"
        "^!MZ>1h<Z%?T{V>I8D3`E4<ksb}{V4<_O!Udh8jXGh|6LRSRB=MBd&&*ptaZO9=aoQbPHNAj6Qm=lS0Z=E%9DPdMZ2nKufL4"
        "S>ga4yQm(^Ba+&}Oq0Nw2`XD(Qpqr{3`D`s`b>Z-N(c@ZZD1v`#^P=Z$Y|15_dTj$<s#jSM%5qEqN`zOhXR0fzwzuAATJqi{"
        "3$%<N0R=$7eyHzV3+&t>;&uW)Q1^&KH_`9$DfBzxakrnpRZ#%uuT7N6tNaXo5q4NFKdf;2aaPY|h8zlj;t@<cAi^7CoTYniy"
        "{?+hDVExsxbap?ZcQA)|mwu0vC!5S~TTl9ucDEnzom`#Xjh>Zsy^?KldH(M(4x?L{RZC+%U%DAr+|L6sR{tG$>rd&n`ceE+L"
        "v_DkBt{zm@qjffqYuI8H1Kf3U@$q~Bldl0#1Atb(}U-y_xBpBX<P(PPj{c*KRthXJwU&w2j>U1VS32?JC^6P*C0*>MNbcYpY"
        "AtzdQwv4EB&9QLxtGjBre?bHFu91*^izKaUKm$a`OFOUSNjc<$JETJk$5n|2+$y&OGAu=(8O<Rv%|YMtq4`i#bshdJfk!wL%"
        "9B6Y(9#pUSNIWwVz!^jIXHs6>mOH{5y`4;8$YGBdXHpG*EfY|nmZx{NgC*KVD;3_hU$D46fv_^~knc346Eci}0~hxobL-X_C"
        "_%AaT=Rb}?ekYUP@UwU?_Y;WRhbb@7a{eRTmkr`hGI;wgb&_wGqK^sikLJ~Y7u20#=xZD^#y~0VS7@rew>0A4cw-cOHM5#8H"
        "rQwLnv)SZ}(Z34XFP~<(JfvPvb#!pt3k;a+;*W>R8hp-AqSvN^qWeHF+(7>(s1=FHW($E;UMvQwD^J|m{g2Q;w)@kG`?h$}N"
        "2Y)|z>n0w(H_4*IHBER{t%fmW-gHbOhw+E!ydlBkTc@64d4hDaZ=%eO8dg7s;QJRJ%6^%->n+3A2cE!e=er+!Its>Z$0O6YA"
        "3NA)#xO$kPwpC;?L=b-gW+!tp9~;KS9o#g|KH(V6mwor!Eo7`~zg2q;T$Xqqc^_Np>R(aP{Fs;B@B?r;S09vUxg)@h37>FpH"
        "ZeW(#7^y<Q|RKf_-U&oAER{?WjT*PKo98+AeDc(6DDmJAr|EW>I)S#bRo=b%2nv|!CIJBv8#t&`;{VC8yw-thpTiUhT1Ag?u"
        "d`L6-nqd>-X8ESd^w~)Mk-DFm;S*60*@MYMK#sjSnepQ-qkHpkA#vE|62$O`UCShtm^YA&r8xlF0+rBIJ7np2thx+HzKJTK^"
        "h;1Gpmv3)UI6A&KJA3xI-V8^-PD3s~PH8?J5|RE5`A*eI3-uPhKjcq;ufI%d<ZqLa7`KS}=K13I`i<(gE7CD%;yTi&_&YZp)"
        "DC?Xv0G2ESOS-2k5%cwkRkkZDiZ9NU!Wo%brIFL`W$yCdp`HxiAXr*$fOnkUb*nTw#uRVQOSw-1(946aKQ~3YfA`vX~wx({("
        "Vb5JyfH(5SiFI>;qSVc|O#-(;A}jZS<M{lz6Ghzj8|Zhb?=Hz%Hv(b=V422~RD21TvMP-YbK4r0UJ5Cv!@N^RMf}VdyMkFzP"
        "4y-;pjqc&>o;QKx=q`3$Z4A-?6>&p*HBHuI|VJP|~xhgAL*D9Az%BoC6+8}JT<WcCDFKHdDnm+go#$+nd>r}{+Fo7>}WRzj4"
        "47BpHCmJHY<W<1Hpfby^smr6?~(sUkk&Z;$GjMTJG*me<fPbXKIlK#?4n_ea%qh2^P>xuT_BN_kM_vRP!pE6@1Mt>IjJN27j"
        "vD*nO<}#)2#`d$`mBf=oip7fIr%nQsT-4i7ER&*T=mV=3U`PfwKr6{tV*U?0Y_qkSwVoAK-29?`i#KL<#i83G+qsg*=bUg%q"
        "jz2;zR9Gk*F-qUPZu>o?ryNg&#)`x63(kZYEyyo;^=7oFQg7-?&rIJnf)4PITc>$ZA6T|aM|^bdaW7i-U?7TCYlC24>TSOt6"
        "{U+ptD|A_*_NHp}D)823*^97+~U`*q5Ds9<l3NMWWTwVUbZJBi5%4;`6bJ!2ig8h~x"
    ),
)

UPPER_INDEX = _array(
    "uint16",
    (
        "c-rmJ>k5M~42I#)Ij2tN`K<SUos&`owHL6__xaJJX#$13HE2|!T9aHJ<_vE2Sczt>d-gH+@bcbhk#9<MHp_qfr<;w{QEBx$b"
        "v%_iC!;^wM<yTj0ssI2000000002^=L?PY0ha"
    ),
)

UPPER_PAGES = _array(
    "uint32",
    (
        "c-rmU4P4EK9>?+XPgz15W=Zm}){<m1GtcuZ#F7|hX04f7GuJiOHZzMEW+b7Rha{CGNs=T<o}V9P#9Y^PUCi9g-GjOAc0cOd-"
        "MQyxa_4T?|Mz;mea`ux|9R}3{{QM67K=INm}8DP=9qK0%@<WHmM?J$f5%t&x{CR@m}AbZm<V@^Wd<TK6H%Cj*_eZ9e2BUD2="
        "g!>3$PF|ScF(CMjVzP9tlXqQY2v+lCc~qSb<cmL>g8h9jlRnHORzTWV!!%o7ZzV2OHeYub(;Q{G7?~<aLHjtVI^qAsg$FgAK"
        "^VM&w}=^066Puoc^|9XqfSyRaL3u-DUkoXs)k|1sk#7?yVsj`5g)cQFy~VG<@|3f{+5e1K_~jtI;^BxWKCvoITT5RDHp7aw6"
        "B=3@aCA_j{Pi^Yh;62v0`iCBsxEJHGuBLypvij_!%Ip&yia}(pr>kqM5j5sVoJQ9$IrAWduBx5;JumY)Ai8QQ2I#weCYmkYx"
        "$ig~gV?A=P!PR`tnsfKga0kQkJB+~ZF%qv~6#jtGcpYyz6ul0{(6=xaZ(|(ZK{&=^0^Y?$yoX7cj43+*RQds?VLBo(1CcsCi"
        "q3K{UvuV|Q#_UJEtabAKpoT-AB3Q5e9?N7&EFN7W6m8pZzcTa@#lSi{$*}SFdtWQ%=xt^u%cn<i6HbsFnXg8o<d*rLw`Jt0e"
        "A)j@hk@6IfUSOgyMyY=037H=KNCA7VXd;9ncY-&>8;dg0AR>0CYzWJbCT)kDdrZF9f4E`rs+_ML+ca4LzRo%G@zGH9VJpHX;"
        "w3kdMvR_OGxN+prxwuoJtm8+))9`>-Dea1e*^F%Ihrj^HQ?a16)sDNbOt`ECAJpEkn`OIx%<dvriYbV6tNqYJvC8v@WBJ@6y"
        "~(Gx-Fg<$kXA3TM==!gDz8UyeQ2IARa<`cjib8gkF`W1dAj;Ug?EJ7?6BMwUtj|3!QDUz@Z$ykmQtUxMOA`PpMj@8J(8f0QE"
        "vak->SdScRKrS{S51WvW&Desi*oN)cft}ce-PnV@*oXZ%fP*-Mk8v2E;0TVQ0LO3~pW+1mh?DpePT|iujlbXw{))3Whx7Oh7"
        "w|bQ;&0~rV9og-r%|2T<8}<<c07j=JdaSkfWdeXL+}!Y;$?*46%50xCESPcb<D4=Ilt}su*{uxdxz`xj<C7iqil}<ljGmxhg"
        "*36ocWgVOWxOs-1bSBj47zf_0OP@n29LN!febzbeW>B=UjYLrs#JA^RWO65raioEOA(ZcqAYZOOb?Sn2KqbuE#J^*I_;Jy4<"
        "~5enc%$kE<utlj<q;w0cH8tDaXcs26p=uHF9c@V1uEvbsIrS{=Sp#(Zs;_%pcv#@$ZspmtLI)#AT}2dF*NKs87WR{N-Z)&A-"
        "Lb)Y&(4N*hY!Rioos2Uc3Yw!O!U0%34L7k{hQm3d>)oE&k8mUI9v(;#IZoK(iGw1f3IzLz}b@2c^@gThL5WG<jKBy00G=Lu("
        ";$b|3MtBsB@fe!maWq9UH2=YToXs)kR*#Fl#d5EG(fin{=)G+Bp&IUoE2_f{HQ<h#dcRvO)V6xx+XL{#gYd#b@J2noAFe)p("
        "ExsE2n!6@p$zQdfU>v;jwlBwlt%?rgflAHYx}Q;sG;g$b%;7t4O54y!_^V$NOhDtT75$uqmEU_*_ZCIo}%@ps?*d6HByaIXR"
        "FcbTy>thK#fsj)i^a?O;nTAWHm)iRnydTHABr*v(#)g$LfA>)ZtC)W_7E&UEQhfrnx%2Pd%U>QV**~)B^RmdO|&^o>EV%XVk"
        "OmdG&&NQT;-_q<*D-qh408s8`kR?eBtb0KUBbV23iWhXcyu9yp>LoKPMWP!Z0k1Q*<k%BX^>xDVBEKU`5AZm0ow)Px6Wp*HH"
        "EE*^j<9)uSjf;Z~H2le5L2Jk~ey$^4Y&HM41+gU8F?TQY+sMB6jU;c^r?v1cI?X{bDkKZ`08?H`JC#sXwDe6>pni`=-s!{4}"
        "HCmmk&QlktF>0(Dr^c&^YLc3)rl_fEnwqX=sF`Y(nyu!jxoV!8uWnJdsXNqN>K=8UdO$s-9#)U21?qA2gnCjvRf@0KXIkg;6"
        "4t%sYq|Tz-eCJ`uzfYyz8Y*_4Ysca+gF3_tHJiwVEbyYeKpv=8f;$;wyy@;SA*@V!Ty24{(-^%fx-TP!Ty24{(-^%fx-TP!T"
        "y24{(-^%fx-TP!Ty24{(-^%fx-TP!Ty24{(-^%fx-TP!Ty24{(-^%fx-TP`S){ketJ@Qj;ur)Rv{g$k%2YH#9Cxw9kQ_=IoN"
        "<)Y(yS5As?Hu1zWKV+pz;Xu?xGg2Yay(`*8pVZ}aDCUH$#sQ}t54RUg$?^|SeVdm|lhtTs`bs?F7wYHPKP+D`4Dc2fP-u4;h"
        "VLk(1e)L^xb+E?wb4p0ZGgVYc;R2{4iQHQEw>ad%5zrpKT_f4zwjMd?BYPdQ<omj%<zhA<#2rY}G`BtaT*5PP%t~yU$pvI`N"
        "YMdIcCf?-xD$=!nhMK8nso83dnycoOa6MbKY`fKIyKL6mcb(gJSj&&71;60?L%zP#KA&-p?L6#I2KI13S=<9hl!Ft>qXH_z8"
        "I|CIdr=uxP!;!~8t#WHs>2O6;EtN`KrPfpopa{)+??Ow=xJ|f{Ck(XaLTHVs*_s$UyV4cE^1}9s#;Ag{%;Q4RCm=wt*zEoJy"
        "kE&TlG<WRX?>$@%CTG8>>yMUe3*QxP{tEeL`)kwpTl<ooQJ%jfLBPEelY4sDWyb8m#tF`>Orb0qQ_?kQ$<fs)N-b>QFUIEq?"
        "p%aCL+_QXOS=|6kYPH`TX{qR$JoxBGFOaGf^6>U{6nd`o=)I^QB^SS|m?W}Rq`x8iz^TWynSTU~FA){j-=tj?cM!u2IvEn8u"
        "8`YIh?ZM8hpW}R#u|MoifCEqAgxcxVZ6#o2g6e;}upSoAwuO3uCRzFdXs>kRw9X_F+R8Og=)idf@^}KpPy-1z(-2BogQuzBn"
        "oBMTH$FHbY)$fbf)7QdIwO7lkj;fPdL3LJL)XHjAwVLXxx~cA}hn>y-zm9vVUaGh1qx!0T>ceUyyBmM2Yhks{SYM0fZT-%qZ"
        "3*Y?q-FkUS2aNGL0{$kuV6Ud;qjcP$8<8CqQleG2)fK>zicMUlC>;~!#g?r0g|+A4$EdEh2tSy$8xLl&nx~u!1DQ4U-N}G*o"
        "_Ib`aMy+*4@nIF10z|N|vRttONIRB~3%e>paG5ZerIdjmu3nKR<l?jDuePs=ZoPbyS_y3aYc}qE=R`s?}6i)lGF*J=EH2UDZ"
        "?dQoU6l)mQa%xH}&HN4Ou2@F*JNF*L#BXo_ZNjuvQ%R%neU&<1VM4(-ta9nlG$;g2rpif#x%cl5xM2t-c=p%;SD8-3uWZHqZ"
        "~`FQB{uiC3+RY%oHt)M!qE^1}9s#;BTRozr~)kCeV)>S=KFV$Q1QGHcE^<lM<+E{I(HdULeE!Ea)8?~L<LG7gat6kLqwTBw0"
        "2C2bnAGNRAUmc(hR0pXcYN$F`9ik3Z!_;BwaCL+_QXQp^R^L#^sAJV}YPdQ<ov2Pyr>IlaX=;QTsYZDeKBdCz!V5m|L-GBzo"
        "fs{TRpZonHBn7clhqV8RZUaV)eJRL%~G?~95q+XQ}fj=>Na(Ux=Y=o?o$t_ht$LB5w$=)uAWd&s;AV`>KXN{dS1PtUR1wOFR"
        "5Rt->8?>E9zDCdm7_nu`EI?79$Qz5RU{TVkwfa49QrI6s$lhRw50nkdD>Jz#3#?EwZo<*;tPpY(OqHA`hF8kIgRn*~_Km=gV"
        "#v^INt#=G=;LtYxv3gA>Z50xH58m1^Di{I0B19d4)rchsy^`s?>*-FomrefXjQ{Lruzm(!GWnxQ#bpe0(NHJ&KN`Tbd^3%a5"
        "k0?_>?Zhs@TYyDWiiN!Mh>1)?dpQ%;&|9OmmwiK5$gmqrRP`r#Vyn<nPwG`*iVx4u^hV9saohZODT*h}ekI!%g|FF7Te{O#O"
        "0uhY97;tS{jZoa^^dShtaE!!gjKMfeD8=cMFclGqLNw+f263f0J(K&g7Kt2AMyh^hNxybl37<_$*6FsN@ycO&9=7Q89du6#="
        "g+hGndk`DeY95L|GP2X`m<04taqXmpN%@pdC%cA>t6dT(|OK!f#VnHrJML{)n(SddhNCuMYqqMIvW3d{;M{(-<kC)qZ-^;zc"
        "#!$>}A~i&wf6f#}AFr1kDZe=SOqQxt-@<%ESQp"
    ),
)

LOWER_INDEX = _array(
    "uint16",
    (
        "c-rmH*$RLl5QX8>zGr*A|C1(O1eGr!{vUXlaTw56vldlawaF)Snf>kydv;AW2iGT``Jwo98UuT=d8$+OYf`H5ZsY;|u2+mM0"
        "RR91000000002ua|6KA0WA"
    ),
)

LOWER_PAGES = _array(
    "uint32",
    (
        "c-rmS3w+J>AII@Cv;6(#kK`|ZX^FMOa+#Ss+b}aTGqaYYnVFf}HrwomnI%a=k|eFgl7w8BB)Q-3W@ct)X6~2VlKfw%y**kU("
        "e&?M)bI0nJRh&$`R#iy`<-(-zq6Q3#u#IaF~%74*O?tPO{SgLh27YLz1W9z>_-L;AQK0Xg+s{3VdUTla&Z)SIEH*2M?p>FI2"
        "&Wk|1@?clLbn^5+z}UhfoUtKxzCFW$-Y{;$J9-@~D7EP!W%!68??KcnnqWA5_KTsD>wCjVDnZPoV~C!p5%fq1oEq;UU`@Pn$"
        "8u{2nuSj>!~?Foa_WA`pov3`I0z5Q{j(V;F{G1QIY3i5P_>yn@kq6=U!k#^QC1!y6cnH!%SdF$r&BGTz1%yo0HD7t`<_rsI9"
        "gzz0aihe*Lkn2A|P#mAV9PcR3cVlF<zJj}-ee2#@!gvD5brC5eEe1YZo5-ac(R^n<!lj$11!*zU*8x@V$l`#*-eEpb(X%)V~"
        "YOKLptiyV2z(#DsW^BP$Y{Pc!z)tMKZtTHc>_a;CBLfGJiG#?(A!NfCV~n}`y!QBAzGs)`dp34qH}+sJ_8}enk%0rq#6e`?5"
        "VCO?IXHq`97P_EAs@$4fD<^0Q#g$?IE!;Qj|;enZ*d8iaRpa#4d0dj=`r76`v=@CZ#=ig{LMdqALjEH-(WS?U@g{RJvLw?He"
        "oZiU@Nv^J9c0vc40U6U@!I|9s7}i1IWZdWZ@99aTqx`f?OO$9*!X&$5DV2IEhm@jWallb2yI+4;!E5#{B&z)UvSQmOtMgW%="
        "vZy?B>3pXz6G>1UXy%Ujf~bepyp(9f|Di?A3=uoTOXhA*%jUt$Hm!b*INRl1$kbPd*G9oAz5HewStTi##CKD`)^Cqrv8)hsn"
        "z%~5mJJT+e}P*19-)w6fF?`1{yU)A;ndcDa0ShnL3Z)v=L9`u=FWnp>;Q}HgQ;XO>p`<Q_bkZe`>`ItgK!c5FUDn7<+e1bXn"
        "6m#(z=3zb-==uxkA}q!dEX6XU>F3MomsZASu`z#-8C=%F6pAo}V+bM;i6{(3G-42oIK*QZhGPU0FcOIvg`~2^`^Ok#{;2UsF"
        "9e`B0?`LS=!;<VLkRj~00v@^`TcJ`2S=Fs92`Rsfk^W?IEEq`F~(uOFXyoN92`f?=ioSMJ_pA!^Eo(<o6o^<!h8;nQ|5DUoH"
        "3t+;~dVL&#}$lr|>N<;qt9>a9qQ8xQ_2}13wst{=OKeS%q~`+p4aro9eE5sGh2q>aF^yzN(+vUG1UvRQ=TeHBb#wgVhjqz^v"
        "c*_fOF6C8|m4XmyM_Rvo8~S0|{G)XC};b*egTmhoCM=Kh<P2U?i?(F+0SjX?B45c(n*{Sbow7=VEoguw_!7{W0G5r{+-h9Vj"
        "<h(#RYF$}{88t3`O81qZB@wUHBhUmQPPSdIS1N!#^9(O3h5RM^;KqR6t6w!!5EaDK4VHo~9|IVYT8?QTK{+y|iT38#^R;{Jh"
        "R_)ZfsXxEIy)HYbj%pLNnc6~ar8=oDYFpJ+byM9{57krkQoU6l)mQaXyQ@9ao~pkZpa!ZzYOorj4p0ZB7XR4BXl<MtU5)>CX"
        "gfhoRFl-vzi|7n-+GKCe%d!d`zGDCeu^$nRi~-b)fsBCnxf8BQ`OmOAMW!-_@h7i=`p-dM`Jp?&Hr{*>zAr&>T-33x>8-Gu2"
        "$coBe|_NI7S<^Z<E@a{abJQJ$K&Wc}Um(3^nuCargsH`7WnESnqwOn<kSpT+jw>(GIR?4>xpxJ37Jxo#2Vi@In`Oqbq#S4Ze"
        "6Det6-g@!wcujJfBrHkm9?0+uKVD?Ef!*1vxB@~o+VM^F)uqLOv-@BT^FR>xDQfts+v)37bZ?bKsUeKdeQ8o~jM;8=|7w`Pq"
        "KoZ*5tXls3MhtNywy;UF8w-~qcGHd+N3jyejK=eV7_5c6rAHjVjU?dVT3Q2ecql<C>Z?a|rCSnra!eqRSDaE+{2dqiPhe*Lk"
        "n2A|PEynfdvt|JXBNPko@tB3NJ{&_3fz|hT{T-~|iAY5KhUe=r*U3Q)Vv%=`w=tCU(TGDlF5Y&13!RTxs<-~>Mk%$lT1LI~z"
        "oyHn71WAqCAG3zMXjn<Q?1qNY7Ny!wN-1WwN*Q{u3D0p=8xz9y6m7j7CFyqs_o`#OSQG?thQ0xsqKs0hP$>sR8Q4Q^;UgUU)"
        "4|TuJ%xSs{U$#8mI=T!D@&)Kpmups^Myc8l{>~dt$U5rw+UA9Mqfh+C=S3QoFM6Rc&`;+ZV4Fxn36Ae(dXxiQ4}%+W|T+52k"
        "%F^|t#O#J(`CiJ-~)d5Sty9l_5&)^=i%?;CTq?^X8A*Y;~{kHsQgUZPH9U)pW=zv5TUzt>q5`tfg27KO~S#iEdTwy8VRUFsf"
        "npSoW?pdKu8-`U#EQFGNiHD4`IPpYTYvqf&}qD3L|Tv8{~mAIzM*VP-hUKgr`j;*C?rIu1lt7X)(YB{xnT2ZZ}R#vO1Rn=;$"
        "^{wx3x8DD{Y@^z$wba_Gomy9|uiBTm`|}!DhxfnMyvu#|sq@p%oV9-h`^T7H=Wx|NH`QJBP(4c+r-sHn_|usWP%m_WH@d<H-"
        "QbJo;fEK{9WSB>UP4dQLwz)WJsQFRjo^sJXo99_hURF2mS~06aDp>j&<1VM4z6eqH*|nII>G~;;92s)KmPvu9Rk!qHAoFsL("
        "~E4AT?ACS0mIYHCl~T<JIA6LNSlwSgjkUj#nqBlhn!T6m_aPO`WdJP?OaZb*7rC&Q|BBbJcn30(GIfSY4{7sms+B>PmGx{YK"
        "ks)OG3xb(6Y9-B#q7?bP;eb+4MPW~iBJmYS{RsJUvMny(h9C)LyHS@pbnQN5&IQLm}j)f?(f)xt`j|EiT*N-eFHQOm03)Cy`"
        "vwUSy{t)f;{tEtv%b+v|SquQ#q)Y__@TGy(`dx-5`2taQHq7Q=57s2R<5cJ0Y48$M|MkvA%jv<IZB%&}B(TG7T;t-Ev7>*H0"
        "z(^!w6q4|YmGRkP%>6$WPw4%xTB)Vf(rOvCtXfX3pjK2Xsg>0#YE`wGYOPjRYp6D=ty)X1t=g$|)%vQv>YzHRP1I&;3$>N%q"
        "`IhWRaezbbyq!9Pt{BHR((`o)lcoN_E3AO{%U|4s0OLQYKS^O9i)b;;cA2$rADi<YP>pJO;8inBz3epMjfk;Q^%_l)Jf{(Cy"
        "MvF%T|-MK1H3WrmC~mIqF<>p1MF?s4iBQs%h$Sb%nZ8U8Sy8*Q)E)jp}A~tGZp?sqR+ys_ANmnyF@~*=mlOtLCZsYJqxEJ*}"
        "Qq&#M>JOX?N%ntENmq25&M@jbXc8o(Y6;ebYPL}N5TQ#3PwheivuL@Tt06P)3KHfW1>a7BB#p#$8}5gzCSPjrSCy1*M<;e&4"
        "Q#q;pP3+Rp)(E~4`XPv*m`M-XLkP^H%tD(r>75eID{nY-d7i&V%8C|qKyvVVLEXHwZ#r0YvL2DD$Bz3epMjfk;Q^%_l)Jf`O"
        "b&5Jwou*D#XQ;_)iaJwGRcEVn)Vb<Bb%DB2U92uu)70ha3U#HrN?on4RoAN<)y?Wwb-TJ#-L39b)71<$Q_WJd)f_dq7|+=$t"
        "vT}xYcKxB_rfzJEljoWENY_;?C>1wq8{p_0qoHb4rl~NG)5CNMKd%<3$#Qlw1yL$;es}3i*|5Dd$^$k+|dyp=mgJ_#=nm>=I"
        "*nf*GL8qAQK0Xg+s{3VdUTla&Z)SIEH*2M*&XYBu?Qp&fqN0;XE$jBEH2XT*eh##Wj3~>kr`T^{E02Qw`LF4W5QAo<S`<i`u"
        "9IJ3NQFsE7J!0DClq0~)~*jnM>6(G1Pe0xi)Bt>FY`xD*)gb7PG8Gv>eR?g$A"
    ),
)

FOLD_INDEX = _array(
    "uint16",
    (
        "c-rmJ2MT~N429w6-g|rhgDN6|+5;&4KWN${EfkWeRi{+F2AOzAbYAsfU!$5mmPhVB`jhOFt2$57$A7w>dwo@A#kU)w65~t%N"
        "AoCTqeTD!00000000000Q+n_Jpo_"
    ),
)

FOLD_PAGES = _array(
    "uint32",
    (
        "c-rmT33N>d9>?+fkgCCurbdlws-!5XCH5^MVvC3f(oofih=?sBA|bX^RaG4|#;8$MB~`W6Uevy?u|-5gL`1|MYmJ)kYkoOR9"
        "W-s7D(?TB&-vbW-+kMC@8-R1hGC95=9puSIp#cVbIHyyF5?O^aTV9>%>81{(>?pj8b&Pk;{Xog5Dp^_M-Y#rNWd{9;y99U0?"
        "9au6r4gTP9qIxkY3i@&*qr(hsMz`EXaer$Ojudhx~XR1@Jc%L?IN$-%$ibVT%`FhZj){|3GoPgcA5CO5$ad!Yi=Ht0;}vPzG"
        "h;;FxvS$~ivZE<2h}n>pq@idpxP#aNFG*oaNoj4jxTZP<<-*oj@(jXl_leTc<=9Kb;w!ePYW2;y-R2{?vC97ht&G3QyHYWWP"
        "KIvT<Sjin|0;Xd0iK79EhpR<edIUD<N00(ghhY^P(h{sVR;208d97#BVWSm3_P9YVik%lu!$5~|H9M0ncF5(g{;|ely71wYb"
        "H*gcT@I%p`@ADm&f5hFQ=JRjPGyeWti1%M?z(#DsW^BP$Y{Pc!z)tMKZtTHc>_aT};{Xog5Dp^_M-Y#rNWd{9;y99U0?9au6"
        "r4gTP9qIxkdCv+z&V`91zf}>T*j3`=6kt0&)$4)XBac^1!m$)%))HM;493**O-fMFc0&w01L4Q-(oSAU@4YiIaXjLzQZc4#u"
        "|K&wOEJs*no}Lgw5E3t=NX`*nyqch27YLz1W9X?8gBd#339;9F8C!N0ESINW^g@;RKR#5-B)^RGdZ{&LACUk%4nKj|;eH{v6"
        "z#CwwN`Sd9N*3O>bD{1?;k8K&cN%&^INf1F9b#4OB448Fn~e2uyI2J<i<3$PH2bos?}36^3RmSY80>iku7wT<~+Y|gVW{R&%"
        "*5cEeV1|SRr5spEKKqLlZ2%<0)!!R5pFcQ&t52Fg3$B#MYJg!-p_sO}hA-b=j_uS|3Ts(%%hivnW&YMT)V}VZZQg_omur-Y6"
        "Mf6)N#u6;WGAzf6yjlD6JFLQLtiktKi*;D9>)c2;VKcU1E4E=fc3|gy?r(8!|55D6jlbhLkJIB`anEJ9=y6#mUQJLF)g(1pO"
        ";J<TG&Nn#P|vFu)$elbKkKZ}{<qFe^$NY6W1GP&4?$F3^H{fzAG*RH-4KB82t*GAp(ldT3%$_?eXZ~R)?*O;t;Zk+APfVo#~"
        "=nF0+Hr!{?lglZ+KmwupWarX*~vU%6bgqwDlOo8S62Kv({q}=d8ydE?AF2T*77RF=qXGimSMW>$?7%xP>2Z8~?){{D?e;G17"
        "dt9`Cr!&Z?{GrZ!VssP3wV>Zy9E-fDZ*NA*=Zsh!m>s-Nnw2B?8*kQ%J^p8aSa{|H@Qv^q*1t&UO0s^ir0>I8M7I!T?ZPEn`"
        "MHeYMz{PpJDJ{H3dUEz;z2taoPq6dP|6T#?(-spqA=!X#WM<@m$3<D94L5M&k24e`KFcic3nBV7{W6u3%`#qoGg7vxVLDRbQ"
        "lleINalb>*AE6k4FbqUE1|b5G7>pr^!cYu*#E<#C(&p>VoX0a|VzTO>mQyRJ6;(&Ia?CF;@1)Z;)LLpCwVv8Qbyi(eSJh2zr"
        "nXSsRS(ru^-{gn_NtHSt9DX5t6fw-)n5%z1JxikSnaL$jmiDKjnuY7)QD1i?a=ZFHCi2|j=s<Jf0TV6^ZdMSg4RvEXZy)IJw"
        "=_WPE)6=Gt`;tEHy@*qju*u--aK0p{MS{XLK~C!F#S@EY<eQ)s^Zhb&a}KU9WCb|3yb~T_3ZLwrSlCwHxbq-}5+QAMiZHX??"
        "t!ki8%NgpYjJW1g&I-{r1hG=?jhzzt2&49(F3E#Zz<@IY&Lq7A&z7T#!w_UHf~yaiu$ylZ}qHOHLaJobiRK_28qKG@(n<hTF"
        "zix*`ZTf6`}yoh4<xxe{W*|s!ZLm8BX171hDTwG5TwyBD0a6)y|Kuy%j#pN5ZjSCvX6;0rl<8syYGu%4*J(RQRmgDzQUfSMU"
        "ZLj*|;`ZNV8$Wb~Ke{0R-4SU2$DiJo-2c{Siw@|BchD8x@oVSzL?86WKty6F*eN65&&By4;$wV*f8$ephA%KX7w2a`j;~psk"
        "8ibZ8C}J5u#kPU2>lR(`8xmJ-|?<v{U&VF`MYQ=m+#MILNNeg*z|y(*~hW1ZI0*s7~3UtdLNgG#Xy8V<oQZtTkG#K&*}Ov(Q"
        "BMO!DW&WiNQ#Hz;*n<_CH!bx>&L<{~Rr7F`@^teFTOe%KoR{JN)AQTl9G(ubTa*Tlv)jYC$#oPg9DhwyK?4Of9aKP)n+%RC~"
        "3wT1ItH%c&LAimIbpS<R=%<D}Cy)LJ<{XVukmeYK(5NNub(QJbpG)#telcP)FUo~oDXt+rQvRA04|+F9+Q`l<eEfEuU<sljS"
        "*wXYhYhN@v|xN7~_6RG7P>d@@VX#aTgxi(tsMyc&s_kor>u<V16a_rMYmVH^*37=^FyDa<bb9oT$fhqTV-tEh}{@Nyt&d~WY"
        ")miFr&ihKs(K)`~n5T6gux_E2KV*3<mgw{{^%K^uyyy1U{L1I=EtV`l{S3;I<)^O)mMqrUqwZ7ps|VG?>Jjy*dMw9nCuuoZO"
        ";J<TG&Nn#P|vFu)k3^BGg;2m>1*mFx)!%|`nGx}`*opOv~TmOHfnygfLc&3tQJviRXeqqT3jummQ+ir_SxURWgq`K?Vy%ZE2"
        "tG!N42tARdveq@aHw4634%``IOu2Ug_ua8f*P<){n8i&e2TkTBz=-hw7Qf{Ag&-lRs^E1NA~%c%vQKqXT^K7JShWo$xj~;~j"
        "KC6;#ca^?#&J`d`u-sEJyrjXJ1{dZ>>E`hQbrG|KURr><xMH#9{vG)D{lKdL)g!2_+~neWNp|9*N5{%U|4s0OLQYHzi#8lr}"
        "(VQRP<p$=A~)M4s~T<*iM+HRaWUY(#$R41vE)hX&!b(%U|ouSTDXQ?sj9CfZbPhFrcQWvXB)#d6+b(OkCU90Y;8??Mh-J)(&"
        "cc{D6JvsJStd<X`htxPVUQJLF)g(1pO;J<TG&Nn#P|vFu)yrz8dQH8d-coO?chtM8#YXS{s*RdoEua=u3#&y`Th&f2rWRLAs"
        "3p}>s=ZoTEu%W9<<tslMb%NQY?I>{V!12)(G3CUjzIK45PBjQz0ezd&=>s>g8m4_0EA&6!Z8RDh{RwFK@^5!7=~j6Mj{&TVH"
        "DoCdGfzDy=?w{+EYK4S9JWVHfnygfLc&3tQJviRXeqqT3jummQ+ir_G)RhjOw74Q!A(yRY$e5T2*yYYpAu<I%++&f$FTfsII"
        "D;+DvVsx~m?lr|PA8tL;@E)mQDLc2>KneyYD3pa!ZzYOvZ{?W=~Up=y{Ku12VX)hKnCIzo+BN2#OLG3r=#oH|~epiWdLsju?"
        "2qb$mUZ?#5NLH1*{PWIov&d|D<>MS)zoukfG=cx<SMe1U8sk&TUsjgDjsB6{r>PB_5x>en-?o@ZHd(~L=fO<%cQ{&YHHBn7c"
        "lhqV8RZUaV)eQB#dQrWsW~$fJ8|p3fwt7dst5)I3sfucFLUq(YP1Hhd)InX;vwjba251OpG=d8n!xc^7hNftS=4gSIa7Qb6p"
        "fx<v23}|jZ?r>ubbt@uf-gFv6W&H=yn`;4o`TQ+dJMrF5K*O&<L3%JbY4%jm+HkfA!viP+CDVLz8IK`{o>5!8exRCjaEmgqt"
        "!9$SaqB_UY(#$R41vE)hX&!b(%U|ouSTDXQ?sj9CfZbPhFrcQWvXB)#d6+b(OkCU8}BFH>#V}t?G7lr@C9+tH!Da)I(~V8m}"
        "g(iE5IXtfu7RIXkCqF5G9^%-?w|l+R}|D&P%NL?t-lO;kn|R7Ev7p*m`yCTgKJ>Yy&_p*|X*A)L_&E@%u_G=UqMq8XZ_1zN%"
        "#t>A&y@XTlaeXKbTpCi0R;&BuSIEF+VM-omT87Gl~Q%J>Wq~Q$GaTXakhx53Ai@1c#xPnYv#Wh^V4cx>n{D9j};Oq6Zbc<02"
        "W#NF=Q4Zx%0dJrpD!~zNqB5$WDyqQ=)lmaAQ46(E2X#>o_0a$g;fzLbL1Vb4o5#61<~)umYB5H>h?h{xVnmlgd6vste*4dUD"
        "sh=AsE*pGZ!v#<WR5w1<@rB!?LcS"
    ),
)

CASE_POOL = _array(
    "uint32",
    (
        "c-l?WJ4*vW5Ww+?XEesBg&!ck-w!OT#KJ{_k&wa!#LlQuV-gh%iXavif|XcFN(&1?1S^S%U}2$!AIQo%?k_jRF#DUGyS;_o%"
        "ZW%%<A^9}w0a_MO(Izd^1kL}jfB?s$aRgFMnt1w#`k9YX~wfrkrj=i#)Za`zGp`3yX3qCy*2Wx=D6k)@*4S+yrB7AzpX&_*X"
        "?G_ZZEW$nwWaT)FY<uOx+*HlEGdj8SJwSM{pcB;dbod1a8J1IEp)Q3+}?Lcm((0QQV8ia33DW{dfWo;7L4)r|=M-#>03Quj3"
        "Lf;61#7%Xkx4@D{G(BHqW__yF(VSA2+XID5~WyG#7&h4YSiXIwWmzwev()_CtNJul2(;U_Pgcg#EEx~VnHy%2LRg!+GvGkwn"
        "VIdgx++#i2@$C>;v=llPx+UJ~k&L97>&olP<z}jD|dyRj*aNaTRjO(W6_oXC=ZNeX?8JBPdS0wCDn`cU<o-y?b|D-(sB>$hV"
        "sQ-+VMor^58h92L@f<E|Wa&RQ{qxLMHU0q6LyNE"
    ),
)


def unicode_arrays() -> dict[str, np.ndarray]:
    """The fields of `strings.Unicode`, by name."""
    return {
        "class_index": CLASS_INDEX,
        "class_pages": CLASS_PAGES,
        "upper_index": UPPER_INDEX,
        "upper_pages": UPPER_PAGES,
        "lower_index": LOWER_INDEX,
        "lower_pages": LOWER_PAGES,
        "fold_index": FOLD_INDEX,
        "fold_pages": FOLD_PAGES,
        "case_pool": CASE_POOL,
    }


def _read(table: str, codepoint: int) -> int:
    tables = unicode_arrays()
    index, pages = tables[f"{table}_index"], tables[f"{table}_pages"]
    return int(pages[(int(index[codepoint >> PAGE_SHIFT]) << PAGE_SHIFT) | (codepoint & 255)])


def character_type(codepoint: int) -> CharacterType:
    """The class bits of one code point."""
    return CharacterType(_read("class", codepoint))


def case_mapping(table: str, codepoint: int) -> str:
    """The full mapping of one code point in `upper`, `lower` or `fold`."""
    value = _read(table, codepoint)
    if value == 0:
        return chr(codepoint)
    if value < MULTIPLE:
        return chr(value)
    start, count = value & 0xFFFFFF, (value >> 24) & 0x7F
    return "".join(map(chr, CASE_POOL[start : start + count]))
