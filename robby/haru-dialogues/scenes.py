"""English character cards. The cards describe a situation; there is no dialogue script."""
from pathlib import Path
import copy
BASE=Path(__file__).parent.resolve()
S1,S2='Maya','Eli'
FAMILY='Maya and Eli are married in Portland, Oregon. Both are native English speakers on the phone together. They have spent three years saving to build their first home. They know one another so well they sometimes finish each other’s sentences. Both speak conversational English.'
def card(name,gender,other,rel,place,who,back='high'):
    return dict(name=name,gender=gender,other_name=other,relationship=rel,situation=place,persona=who,backchannel=back)
def couple(key,title,desc,style,place,p1,p2,seed,refs=True):
    return dict(id=key,title=title,description=desc,style=style,reference=refs,seed=seed,min_s=54,max_s=72,
                cards=[card(S1,'female',S2,FAMILY,place,p1),card(S2,'male',S1,FAMILY,place,p2)])
happy=couple('green-light','We got the house','Two pieces of good news arrive on the same afternoon.','Excited interruptions',
    'This phone call starts the instant the bank emails its approval for their home construction loan. Maya has the approval. Eli has just received a surprisingly low fixed-price building quote. Each person has different good news. They share it now, then dream out loud about a sunlit kitchen, a porch, and who will get the first dinner invitation.',
    'The first thing out of her mouth is “Eli, the bank said yes! We got the loan!” The entire conversation is in American English. Maya can barely get the words out because she is smiling so hard. She opens immediately with the news that their building loan has been approved. She quotes the bank and waits just long enough for Eli to catch it. Each time he tops her news, she breaks in with laughter, a quick question or a bigger idea of her own. Specific, affectionate, exuberant. Speak English.',
    'His first words are “Wait, they approved it? Because I have news too!” He only speaks English. Eli is the kind of spouse who says wait, wait as he starts laughing. When he hears about the loan he bursts in with his own surprise: the builder can do the whole house for thirty thousand dollars less. He tops Maya’s ideas, then makes room for hers. He talks directly to Maya in animated English.',341)
# Give this scene room to move beyond the two pieces of news into a concrete plan.
happy.update(min_s=76,max_s=92)
happy['cards'][0]['situation'] += " Maya already knows which chair goes on their porch. As soon as Eli shares the builder's price she starts planning the first dinner there for her sister. She asks him about the kitchen."
happy['cards'][1]['situation'] += " He invites her to imagine the first Sunday in their new kitchen, pancakes for everyone. They talk in English even when excited."
argument=couple('the-deposit','You sent the deposit?','A missing signature turns a building decision into a question of trust.','Defensive interruptions',
    'Married couple, same house project. A ten-thousand-dollar nonrefundable deposit has left their joint savings. Eli sent it to the builder without talking to Maya first. Maya has just seen the bank alert. The bank never promised the rest of the loan. The call begins in the middle of this discovery. Neither feels heard.',
    'She opens the call in English with “Eli, why is ten thousand dollars missing from our account?” She speaks American English throughout. Maya calls Eli furious. Her first question is why he sent ten thousand dollars without telling her. She talks over excuses, pins him to details, then cracks: she feels it is easier for him to ask a stranger than trust his wife. Sharp, personal and vulnerable at once. Stay in the argument and use natural spoken English.',
    'His first outburst in English is “They gave me until noon! What was I supposed to do?” Eli feels cornered. He cuts in to insist the deadline was real. He accuses Maya of asking him to handle everything then treating him like a child. Defiance gives way to hurt when she names the broken trust. He does not smooth things over immediately. His English is fast, defensive and imperfect.',529)
argument['cards'][0]['situation'] += " It is a tense English-language argument already in progress. This deposit was also their emergency fund. Maya is scared of losing everything and furious that Eli signed for both of them. Her voice leaps from a shout to a hurt tremble; when he blames her she cuts across his words."
argument['cards'][1]['situation'] += " The conversation is already heated. He fires back too quickly that she always leaves the paperwork to him. When she says she is scared he admits he was scared too, loudly, still defensive. They speak directly to one another in English."
control=copy.deepcopy(happy);control.update(id='green-light-unanchored',title='The same good news, uncast',reference=False)
duel=dict(id='pitch-battle',title='One night at the planetarium',description='Two show producers keep trying to steal each other’s punchline.',style='Competitive one-upmanship',reference=False,seed=743,min_s=38,max_s=52,
 cards=[card('Kit','female','Dev','Old friends and rival planetarium show producers; they are speaking English.',
 'They have one late-night show slot. Kit is pitching a live space show staged as a train running through the stars. Dev keeps pitching a bigger ending.',
 'Kit is a mischievous fast-talking producer. She opens by pitching her impossible star train. Cut in on the exact detail you can improve, laugh, make your own suggestion, then leave a gap. Each pitch must build on the last one.'),
 card('Dev','male','Kit','Kit and Dev are competitive friends, talking in English.',
 'They have one night to stage an over-the-top planetarium show about a train through space.',
 'Dev is a dry comic and a shameless one-upper. Interrupt with Wait and a sharper, sillier twist. His voice is relaxed until an idea gets him excited. He listens for a specific word to play off.')])
gentle=dict(id='quiet-corrections',title='The listening bench',description='An exacting sound engineer and an enthusiastic designer negotiate space to speak.',style='Gentle clarification',reference=False,seed=674,min_s=38,max_s=52,
 cards=[card('June','female','Noah','They are friends building a sound bench for the town garden. They speak English.',
 'June has tested their prototype bench. It plays birdsong when a visitor sits down, but last night it played at midnight.',
 'June is an observant engineer. She opens with the midnight test result. She leaves generous space and cuts in very softly only to correct the crucial technical detail. Short lines; warm dry humor.','low'),
 card('Noah','male','June','June and Noah collaborate on accessible garden installations. They speak English.',
 'The bench sometimes plays birdsong at midnight. Noah wants to fix it without waking the neighbors again.',
 'Noah sketches aloud with an easy, imaginative voice. He guesses a cause, yields mid-thought when June clarifies, and talks through a small fix. His interruptions start with quick, friendly clarifying questions.','mid')])
counter=copy.deepcopy(argument);counter.update(id='deposit-unanchored',title='The same dispute, uncast',reference=False)
SCENES=[happy,argument,control,counter,duel,gentle]
