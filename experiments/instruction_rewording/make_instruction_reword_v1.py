"""Build instruction_reword_v1.json: 20 rewordings for each of the 40 training instructions (Run P).

Written from the 40 training instructions of lerobot/libero_plus only. The benchmark's rewritten (Language)
test instructions were not used or looked at; the kinds of rewording are ordinary ones: other verbs, other word
order, polite or longer requests, shorter commands, goal statements, capital letters and punctuation.
Object and place names are kept; a few sentences name the container (can, bottle, carton, box).

Tasks that share one sentence structure use shared frames; a fixed 20 of 30 frames are drawn per task
(a pure function of the instruction text). The other tasks are written out one by one. Every sentence is
checked by instruction_reword.validate. The output file is the frozen artefact; this script only documents
how it was made.

    python make_instruction_reword_v1.py <new output.json>
"""
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import instruction_reword as R

TURN_ON = ['turn on', 'turn the stove on', 'switch on', 'switch the stove on', 'turned on', 'turn it on',
           'switch it on', 'turning it on', 'switched on', 'power on']

# ------------------------------------------------------------------ libero_spatial: the ten "black bowl" tasks
# {L}: where the bowl is; {R}: the same as a clause, for sentences where a bare place would be ambiguous.
SPATIAL_FRAMES = [
    'grab the black bowl {L} and put it on the plate',
    'take the black bowl {L} and set it on the plate',
    'lift the black bowl {L} and place it onto the plate',
    'move the black bowl {R} onto the plate',
    'pick the black bowl {L} up and set it down on the plate',
    'the black bowl {L} should be picked up and placed on the plate',
    'find the black bowl {L}, pick it up, and place it on the plate',
    'please pick up the black bowl {L} and place it on the plate',
    'could you pick up the black bowl {L} and put it on the plate?',
    'I need the black bowl {R} moved onto the plate',
    'your task is to pick up the black bowl {L} and put it on the plate',
    'there is a black bowl {L}; pick it up and place it on the plate',
    'get the black bowl {R} and transfer it onto the plate',
    'Pick up the black bowl {L}, then place it on the plate.',
    'put the black bowl {R} on the plate',
    'carry the black bowl {R} over to the plate and set it down there',
    'first grasp the black bowl {L}, then place it on the plate',
    'relocate the black bowl {R} to the plate',
    'we want the black bowl {R} on the plate, so pick it up and put it there',
    'go ahead and pick up the black bowl {L}, and then put it on the plate',
    'pick up the black bowl {L} and set it on the plate',
    'take hold of the black bowl {L} and place it on top of the plate',
    'the plate is where the black bowl {R} belongs; pick the bowl up and place it there',
    'can you grab the black bowl {L} and place it on the plate?',
    'Take the black bowl {L} and put it onto the plate.',
    'look for the black bowl {L} and move it onto the plate',
    'pick up the black bowl {L} and put it down on the plate',
    'the black bowl {R} needs to go on the plate; pick it up and place it',
    'I would like you to pick up the black bowl {L} and place it on the plate',
    'place the black bowl {R} on the plate',
]


def beside(thing):
    return dict(L=[f'next to the {thing}', f'beside the {thing}', f'right next to the {thing}', f'by the {thing}'],
                R=[f'that is next to the {thing}', f'sitting beside the {thing}', f'that sits next to the {thing}'])


def on_top(thing):
    return dict(L=[f'on the {thing}', f'on top of the {thing}', f'sitting on the {thing}', f'resting on top of the {thing}'],
                R=[f'that is on the {thing}', f'sitting on top of the {thing}', f'that rests on the {thing}'])


SPATIAL = {
    'pick up the black bowl between the plate and the ramekin and place it on the plate': dict(
        L=['between the plate and the ramekin', 'between the ramekin and the plate',
           'in between the plate and the ramekin', 'located between the plate and the ramekin'],
        R=['that is between the plate and the ramekin', 'sitting between the ramekin and the plate',
           'that sits between the plate and the ramekin'],
        must=[['black bowl'], ['between'], ['ramekin'], ['plate']],
        never=['cookie', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'next to', 'beside']),
    'pick up the black bowl from table center and place it on the plate': dict(
        L=['at the center of the table', 'in the middle of the table', 'in the center of the table', 'at the table center'],
        R=['that is at the center of the table', 'sitting in the middle of the table', 'that sits in the center of the table'],
        must=[['black bowl'], ['center of the table', 'middle of the table', 'table center'], ['plate']],
        never=['ramekin', 'cookie', 'stove', 'cabinet', 'drawer', 'between', 'next to', 'beside', 'by the plate']),
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate': dict(
        L=['in the top drawer of the wooden cabinet', 'inside the top drawer of the wooden cabinet',
           "in the wooden cabinet's top drawer", 'lying in the top drawer of the wooden cabinet'],
        R=['that is in the top drawer of the wooden cabinet', 'sitting inside the top drawer of the wooden cabinet',
           "that is inside the wooden cabinet's top drawer"],
        must=[['black bowl'], ['top drawer'], ['wooden cabinet'], ['plate']],
        never=['ramekin', 'cookie', 'stove', 'center', 'middle', 'between', 'next to', 'beside',
               'on the wooden cabinet', 'on top of the wooden cabinet', 'bottom drawer', 'middle drawer']),
    'pick up the black bowl next to the cookie box and place it on the plate': dict(
        **beside('cookie box'),
        must=[['black bowl'], ['next to the cookie box', 'beside the cookie box', 'by the cookie box'], ['plate']],
        never=['ramekin', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'between', 'on the cookie box', 'on top of the cookie box']),
    'pick up the black bowl next to the plate and place it on the plate': dict(
        **beside('plate'),
        must=[['black bowl'], ['next to the plate', 'beside the plate', 'by the plate']],
        never=['ramekin', 'cookie', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'between']),
    'pick up the black bowl next to the ramekin and place it on the plate': dict(
        **beside('ramekin'),
        must=[['black bowl'], ['next to the ramekin', 'beside the ramekin', 'by the ramekin'], ['plate']],
        never=['cookie', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'between', 'on the ramekin', 'on top of the ramekin']),
    'pick up the black bowl on the cookie box and place it on the plate': dict(
        **on_top('cookie box'),
        must=[['black bowl'], ['on the cookie box', 'on top of the cookie box'], ['plate']],
        never=['ramekin', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'between', 'next to', 'beside', 'by the']),
    'pick up the black bowl on the ramekin and place it on the plate': dict(
        **on_top('ramekin'),
        must=[['black bowl'], ['on the ramekin', 'on top of the ramekin'], ['plate']],
        never=['cookie', 'stove', 'cabinet', 'drawer', 'center', 'middle', 'between', 'next to', 'beside', 'by the']),
    'pick up the black bowl on the stove and place it on the plate': dict(
        **on_top('stove'),
        must=[['black bowl'], ['on the stove', 'on top of the stove'], ['plate']],
        never=['ramekin', 'cookie', 'cabinet', 'drawer', 'center', 'middle', 'between', 'next to', 'beside', 'by the', 'turn on']),
    'pick up the black bowl on the wooden cabinet and place it on the plate': dict(
        **on_top('wooden cabinet'),
        must=[['black bowl'], ['on the wooden cabinet', 'on top of the wooden cabinet'], ['plate']],
        never=['ramekin', 'cookie', 'stove', 'drawer', 'center', 'middle', 'between', 'next to', 'beside', 'by the']),
}

# ------------------------------------------------------------------ libero_object: the ten "basket" tasks
# {O}: the object's name; {C}: the object with its container.
OBJECT_FRAMES = [
    'grab the {O} and put it in the basket',
    'take the {O} and drop it into the basket',
    'lift the {O} and place it inside the basket',
    'move the {O} into the basket',
    'put the {O} in the basket',
    'pick the {O} up and set it in the basket',
    'the {O} should go in the basket; pick it up and place it there',
    'find the {C}, pick it up, and put it in the basket',
    'please pick up the {O} and place it in the basket',
    'could you put the {O} into the basket?',
    'I need the {O} placed in the basket',
    'your task is to pick up the {O} and place it into the basket',
    'get the {C} and transfer it to the basket',
    'Pick up the {O}, then place it in the basket.',
    'place the {O} into the basket',
    'the basket needs the {O} in it, so pick it up and put it in',
    'first grasp the {O}, then lower it into the basket',
    'of the items here, pick up the {O} and put it in the basket',
    'go ahead and pick up the {O}, then put it in the basket',
    'we want the {O} in the basket; grab it and place it inside',
    'pick up the {C} and put it in the basket',
    'take hold of the {O} and set it down inside the basket',
    'can you grab the {O} and place it in the basket?',
    'Take the {O} and put it into the basket.',
    'look for the {O} and move it into the basket',
    'the {C} goes in the basket; pick it up and drop it in',
    'I would like you to pick up the {O} and place it in the basket',
    'collect the {O} and place it in the basket',
    'pick up the {O} and place it inside the basket',
    'put the {C} into the basket',
]
OBJECTS = {   # name in the instruction: (names used for {O}, name used for {C})
    'alphabet soup': (['alphabet soup'], 'can of alphabet soup'),
    'bbq sauce': (['bbq sauce', 'barbecue sauce'], 'bottle of bbq sauce'),
    'butter': (['butter'], 'box of butter'),
    'chocolate pudding': (['chocolate pudding'], 'box of chocolate pudding'),
    'cream cheese': (['cream cheese'], 'box of cream cheese'),
    'ketchup': (['ketchup'], 'bottle of ketchup'),
    'milk': (['milk'], 'carton of milk'),
    'orange juice': (['orange juice'], 'carton of orange juice'),
    'salad dressing': (['salad dressing'], 'bottle of salad dressing'),
    'tomato sauce': (['tomato sauce'], 'can of tomato sauce'),
}

# ------------------------------------------------------------------ libero_goal: six "put A somewhere" tasks
# {A}: the object; {B}, {B2}, {B3}: three ways to name the same destination.
PUT_FRAMES = [
    'place the {A} {B}',
    'set the {A} {B}',
    'move the {A} {B2}',
    'pick up the {A} and put it {B}',
    'grab the {A} and place it {B}',
    'the {A} should be placed {B}',
    'please put the {A} {B}',
    'could you put the {A} {B}?',
    'I need the {A} put {B}',
    'your task is to put the {A} {B}',
    'take the {A} and set it down {B}',
    'Put the {A} {B}, please.',
    'go ahead and place the {A} {B2}',
    'lift the {A} and rest it {B}',
    'get the {A} {B2}',
    'make sure the {A} ends up {B}',
    'first pick up the {A}, then place it {B}',
    'we want the {A} {B}, so move it there',
    'transfer the {A} {B2}',
    'can you set the {A} {B3}?',
    'pick the {A} up and set it {B}',
    'the {A} belongs {B}; put it there',
    'find the {A} and move it {B2}',
    'Take the {A} and place it {B}.',
    'I would like you to put the {A} {B}',
    'position the {A} {B}',
    'the {A} needs to go {B3}; pick it up and place it',
    'carry the {A} over and put it {B}',
    'bring the {A} over and set it {B}',
    'put the {A} {B3}',
]
CABINET_TOP = dict(B='on top of the cabinet', B2='onto the top of the cabinet', B3='on the top of the cabinet')
CABINET_TOP_MUST = ['on top of the cabinet', 'onto the top of the cabinet', 'on the top of the cabinet']
PUT = {
    'put the bowl on the plate': dict(
        A='bowl', B='on the plate', B2='onto the plate', B3='on top of the plate',
        must=[['bowl'], ['on the plate', 'onto the plate', 'on top of the plate']],
        never=['stove', 'cabinet', 'drawer', 'wine', 'cream cheese', 'black bowl', 'rack', 'in the bowl']),
    'put the bowl on the stove': dict(
        A='bowl', B='on the stove', B2='onto the stove', B3='on top of the stove',
        must=[['bowl'], ['on the stove', 'onto the stove', 'on top of the stove']],
        never=['plate', 'cabinet', 'drawer', 'wine', 'cream cheese', 'black bowl', 'rack', 'turn on', 'switch on', 'moka']),
    'put the bowl on top of the cabinet': dict(
        A='bowl', **CABINET_TOP, must=[['bowl'], CABINET_TOP_MUST],
        never=['plate', 'stove', 'drawer', 'wine', 'cream cheese', 'black bowl', 'rack', 'inside']),
    'put the cream cheese in the bowl': dict(
        A='cream cheese', B='in the bowl', B2='into the bowl', B3='inside the bowl',
        must=[['cream cheese'], ['in the bowl', 'into the bowl', 'inside the bowl']],
        never=['plate', 'stove', 'cabinet', 'drawer', 'wine', 'basket', 'rack', 'box']),
    'put the wine bottle on the rack': dict(
        A='wine bottle', B='on the rack', B2='onto the rack', B3='on the wine rack',
        must=[['wine bottle'], ['on the rack', 'onto the rack', 'on the wine rack']],
        never=['cabinet', 'bowl', 'plate', 'stove', 'drawer', 'cream cheese']),
    'put the wine bottle on top of the cabinet': dict(
        A='wine bottle', **CABINET_TOP, must=[['wine bottle'], CABINET_TOP_MUST],
        never=['rack', 'bowl', 'plate', 'stove', 'drawer', 'cream cheese']),
}

# ------------------------------------------------------------------ libero_10: three "both in the basket" tasks
BOTH_FRAMES = [
    'place both the {X} and the {Y} in the basket',
    'put the {X} and the {Y} into the basket',
    'move both the {X} and the {Y} into the basket',
    'pick up the {X} and the {Y} and put them both in the basket',
    'put the {Y} and the {X} in the basket',
    'the {X} and the {Y} should both be placed in the basket',
    'please put both the {X} and the {Y} in the basket',
    'could you put both the {X} and the {Y} in the basket?',
    'I need the {X} and the {Y} put in the basket',
    'your task is to put both the {X} and the {Y} in the basket',
    'take the {X} and the {Y} and drop them into the basket',
    'Put both the {X} and the {Y} in the basket, please.',
    'go ahead and place the {X} and the {Y} inside the basket',
    'put the {X} in the basket and put the {Y} in the basket too',
    'get both the {X} and the {Y} into the basket',
    'make sure the {X} and the {Y} both end up in the basket',
    'the basket should hold both the {X} and the {Y}; put them in',
    'we want the {X} and the {Y} in the basket, so put them both in',
    'collect the {X} and the {Y} and place them in the basket',
    'can you put the {X} and the {Y} in the basket?',
]
OTHER_FOOD = ['ketchup', 'milk', 'orange juice', 'bbq', 'salad dressing', 'chocolate pudding', 'mug', 'stove']
BOTH = {
    'put both the alphabet soup and the cream cheese box in the basket': dict(
        X='alphabet soup', Y='cream cheese box', must=[['alphabet soup'], ['cream cheese box'], ['basket']],
        never=['tomato sauce', 'butter'] + OTHER_FOOD),
    'put both the alphabet soup and the tomato sauce in the basket': dict(
        X='alphabet soup', Y='tomato sauce', must=[['alphabet soup'], ['tomato sauce'], ['basket']],
        never=['cream cheese', 'butter'] + OTHER_FOOD),
    'put both the cream cheese box and the butter in the basket': dict(
        X='cream cheese box', Y='butter', must=[['cream cheese box'], ['butter'], ['basket']],
        never=['alphabet soup', 'tomato sauce'] + OTHER_FOOD),
}

# ------------------------------------------------------------------ tasks written out one by one
SINGLE = {
    'open the middle drawer of the cabinet': dict(
        suite='libero_goal',
        must=[['open', 'opened', 'pull', 'slide'], ['middle drawer', 'drawer in the middle']],
        never=['top drawer', 'bottom drawer', 'bowl', 'plate', 'stove', 'wine', 'cream cheese', 'close', 'shut'],
        rewordings=[
            'pull open the middle drawer of the cabinet',
            'slide the middle drawer of the cabinet open',
            "open up the cabinet's middle drawer",
            'the middle drawer of the cabinet should be opened',
            'please open the middle drawer of the cabinet',
            'could you open the middle drawer of the cabinet?',
            'I need the middle drawer of the cabinet opened',
            'your task is to open the middle drawer of the cabinet',
            'pull the middle drawer of the cabinet out so that it is open',
            'get the middle drawer of the cabinet open',
            "Open the cabinet's middle drawer.",
            'go ahead and open the middle drawer of the cabinet',
            'grab the handle of the middle drawer and pull it open',
            'open the middle drawer',
            "of the cabinet's drawers, open the middle drawer",
            'make sure the middle drawer of the cabinet ends up open',
            'reach for the middle drawer of the cabinet and open it',
            'we want the middle drawer of the cabinet open, so pull it out',
            'open the drawer in the middle of the cabinet',
            "can you pull the cabinet's middle drawer open?",
        ]),
    'open the top drawer and put the bowl inside': dict(
        suite='libero_goal',
        must=[['open', 'opened', 'opening', 'pull'], ['top drawer'], ['bowl'],
              ['inside', 'in it', 'into it', 'into the drawer', 'in there']],
        never=['middle drawer', 'bottom drawer', 'plate', 'stove', 'wine', 'cream cheese', 'on top of', 'black bowl', 'close', 'shut'],
        rewordings=[
            'pull open the top drawer and place the bowl inside',
            'open the top drawer, then put the bowl in it',
            'slide the top drawer open and set the bowl inside it',
            'open the top drawer and place the bowl into it',
            'the bowl goes inside the top drawer; open the top drawer and put it in',
            'please open the top drawer and put the bowl inside',
            'could you open the top drawer and place the bowl in it?',
            'I need the top drawer opened and the bowl put inside',
            'your task is to open the top drawer and put the bowl inside it',
            'first open the top drawer, then put the bowl inside',
            'Open the top drawer, and then put the bowl inside.',
            'go ahead and open the top drawer, then drop the bowl inside',
            'open the top drawer of the cabinet and put the bowl inside',
            'pull the top drawer out and put the bowl into the drawer',
            'get the top drawer open and move the bowl inside it',
            'store the bowl inside the top drawer after opening it',
            'make sure the top drawer is open and the bowl is inside it',
            'open the top drawer so you can place the bowl inside',
            'we want the bowl inside the top drawer, so open the top drawer and put the bowl in',
            'can you pull open the top drawer and put the bowl in there?',
        ]),
    'push the plate to the front of the stove': dict(
        suite='libero_goal',
        must=[['push', 'pushed', 'pushing', 'slide', 'shove', 'nudge'], ['plate'], ['front of the stove']],
        never=['bowl', 'drawer', 'cabinet', 'wine', 'cream cheese', 'turn on', 'switch on', 'rack'],
        rewordings=[
            'slide the plate to the front of the stove',
            'move the plate to the front of the stove by pushing it',
            'push the plate so that it sits in front of the stove',
            'push the plate over to the front of the stove',
            'the plate should be pushed to the front of the stove',
            'please push the plate to the front of the stove',
            'could you push the plate to the front of the stove?',
            'I need the plate pushed to the front of the stove',
            'your task is to push the plate to the front of the stove',
            'shove the plate to the front of the stove',
            'Push the plate to the front of the stove, please.',
            'go ahead and slide the plate in front of the stove',
            'nudge the plate along until it is in front of the stove',
            'push the plate until it reaches the front of the stove',
            'get the plate to the front of the stove by pushing it there',
            'make sure the plate ends up in front of the stove; push it there',
            'give the plate a push toward the front of the stove',
            'we want the plate in front of the stove, so push it over',
            'slide the plate along until it is at the front of the stove',
            'can you push the plate to the front of the stove for me?',
        ]),
    'turn on the stove': dict(
        suite='libero_goal',
        must=[TURN_ON, ['stove']],
        never=['bowl', 'plate', 'cabinet', 'drawer', 'wine', 'cream cheese', 'moka', 'turn off', 'switch off'],
        rewordings=[
            'switch on the stove',
            'turn the stove on',
            'switch the stove on',
            'get the stove turned on',
            'the stove should be turned on',
            'please turn on the stove',
            'could you turn on the stove?',
            'I need the stove turned on',
            'your task is to turn on the stove',
            'turn the knob so that the stove is switched on',
            'Turn on the stove, please.',
            'go ahead and switch on the stove',
            'make sure the stove is turned on',
            'power on the stove',
            'the stove is off right now; turn it on',
            'have the stove switched on',
            'reach for the stove and turn it on',
            'we want the stove on, so switch it on',
            'start the stove by turning it on',
            'can you turn the stove on for me?',
        ]),
    'pick up the book and place it in the back compartment of the caddy': dict(
        suite='libero_10',
        must=[['book'], ['back compartment', 'rear compartment'], ['caddy']],
        never=['front compartment', 'left compartment', 'right compartment', 'mug', 'moka', 'basket', 'drawer', 'microwave', 'stove'],
        rewordings=[
            'grab the book and put it in the back compartment of the caddy',
            'take the book and set it in the back compartment of the caddy',
            'place the book in the back compartment of the caddy',
            'move the book into the back compartment of the caddy',
            "put the book into the caddy's back compartment",
            'the book should be placed in the back compartment of the caddy',
            'please pick up the book and place it in the back compartment of the caddy',
            'could you put the book in the back compartment of the caddy?',
            "I need the book placed in the caddy's back compartment",
            'your task is to pick up the book and put it in the back compartment of the caddy',
            'lift the book and slide it into the back compartment of the caddy',
            'Pick up the book, then place it in the back compartment of the caddy.',
            'go ahead and pick up the book, then put it in the rear compartment of the caddy',
            'find the book and place it inside the back compartment of the caddy',
            'get the book into the back compartment of the caddy',
            'make sure the book ends up in the back compartment of the caddy',
            "first grasp the book, then place it in the caddy's back compartment",
            'we want the book in the back compartment of the caddy, so pick it up and put it there',
            'store the book in the rear compartment of the caddy',
            'can you pick up the book and put it into the back compartment of the caddy?',
        ]),
    'put both moka pots on the stove': dict(
        suite='libero_10',
        must=[['both moka pots', 'two moka pots', 'both of the moka pots', 'other moka pot'],
              ['on the stove', 'onto the stove', 'on top of the stove']],
        never=['turn on', 'switch on', 'basket', 'mug', 'drawer', 'microwave', 'book'],
        rewordings=[
            'place both moka pots on the stove',
            'set both moka pots on the stove',
            'move both moka pots onto the stove',
            'put the two moka pots on the stove',
            'pick up both moka pots and put them on the stove',
            'both moka pots should be placed on the stove',
            'please put both moka pots on the stove',
            'could you put both moka pots on the stove?',
            'I need both moka pots put on the stove',
            'your task is to put both moka pots on the stove',
            'take both of the moka pots and set them on the stove',
            'Put both moka pots on the stove, please.',
            'go ahead and place both moka pots onto the stove',
            'put one moka pot on the stove and put the other moka pot on the stove as well',
            'get both moka pots onto the stove',
            'make sure both moka pots end up on the stove',
            'move the two moka pots, one after the other, onto the stove',
            'we want both moka pots on the stove, so place them there',
            'there are two moka pots; put both of them on the stove',
            'can you set both moka pots on top of the stove?',
        ]),
    'put the black bowl in the bottom drawer of the cabinet and close it': dict(
        suite='libero_10',
        must=[['black bowl'], ['bottom drawer'], ['close', 'closed', 'shut']],
        never=['top drawer', 'middle drawer', 'plate', 'stove', 'mug', 'microwave', 'basket'],
        rewordings=[
            'place the black bowl in the bottom drawer of the cabinet and close it',
            'put the black bowl into the bottom drawer of the cabinet, then close the drawer',
            'set the black bowl inside the bottom drawer of the cabinet and shut it',
            "move the black bowl into the cabinet's bottom drawer and close the drawer",
            'pick up the black bowl, put it in the bottom drawer of the cabinet, and close the drawer',
            'the black bowl should go in the bottom drawer of the cabinet, and the drawer should then be closed',
            'please put the black bowl in the bottom drawer of the cabinet and close it',
            'could you put the black bowl in the bottom drawer of the cabinet and close it?',
            'I need the black bowl put in the bottom drawer of the cabinet and the drawer closed',
            'your task is to put the black bowl in the bottom drawer of the cabinet and close it',
            'take the black bowl, place it in the bottom drawer of the cabinet, and push the drawer shut',
            'Put the black bowl in the bottom drawer of the cabinet, and then close it.',
            'go ahead and put the black bowl in the bottom drawer of the cabinet, then shut the drawer',
            'store the black bowl in the bottom drawer of the cabinet and close the drawer afterwards',
            'get the black bowl into the bottom drawer of the cabinet and close it',
            'make sure the black bowl ends up in the bottom drawer of the cabinet with the drawer closed',
            'first put the black bowl in the bottom drawer of the cabinet, then close that drawer',
            'we want the black bowl inside the bottom drawer of the cabinet, so put it in and close the drawer',
            "put the black bowl in the cabinet's bottom drawer and shut it",
            'can you place the black bowl in the bottom drawer of the cabinet and close the drawer?',
        ]),
    'put the white mug on the left plate and put the yellow and white mug on the right plate': dict(
        suite='libero_10',
        must=[['white mug'], ['yellow and white mug'], ['left plate', 'plate on the left'], ['right plate', 'plate on the right']],
        never=['microwave', 'chocolate pudding', 'basket', 'stove', 'drawer', 'right of the plate'],
        pattern=[r'(?<!yellow and )white mug\b.*\bleft\b.*\byellow and white mug\b.*\bright\b',
                 r'\bleft plate\b.*(?<!yellow and )white mug\b.*\bright plate\b.*\byellow and white mug\b'],
        rewordings=[
            'place the white mug on the left plate and place the yellow and white mug on the right plate',
            'set the white mug on the left plate and set the yellow and white mug on the right plate',
            'put the white mug on the left plate and the yellow and white mug on the right plate',
            'move the white mug onto the left plate and the yellow and white mug onto the right plate',
            'the white mug goes on the left plate and the yellow and white mug goes on the right plate',
            'the white mug should be placed on the left plate, and the yellow and white mug on the right plate',
            'please put the white mug on the left plate and the yellow and white mug on the right plate',
            'could you put the white mug on the left plate and the yellow and white mug on the right plate?',
            'I need the white mug on the left plate and the yellow and white mug on the right plate',
            'your task is to put the white mug on the left plate and the yellow and white mug on the right plate',
            'pick up the white mug and set it on the left plate, and put the yellow and white mug on the right plate',
            'Put the white mug on the left plate, and put the yellow and white mug on the right plate, please.',
            'go ahead and place the white mug on the left plate and the yellow and white mug on the right plate',
            'put the white mug on the plate on the left and the yellow and white mug on the plate on the right',
            'get the white mug onto the left plate and the yellow and white mug onto the right plate',
            'make sure the white mug ends up on the left plate and the yellow and white mug ends up on the right plate',
            'the left plate is for the white mug and the right plate is for the yellow and white mug; put them there',
            'we want the white mug on the left plate and the yellow and white mug on the right plate',
            'take the white mug to the left plate and the yellow and white mug to the right plate',
            'can you place the white mug on the left plate and the yellow and white mug on the right plate?',
        ]),
    'put the white mug on the plate and put the chocolate pudding to the right of the plate': dict(
        suite='libero_10',
        must=[['white mug'], ['chocolate pudding'], ['right of the plate'], ['on the plate', 'onto the plate', 'on top of the plate']],
        never=['yellow', 'left plate', 'right plate', 'microwave', 'basket', 'left of'],
        pattern=[r'(?<!yellow and )white mug\b.*\b(on|onto|on top of) the plate\b.*\bchocolate pudding\b.*\bright of the plate\b'],
        rewordings=[
            'place the white mug on the plate and place the chocolate pudding to the right of the plate',
            'set the white mug on the plate and set the chocolate pudding to the right of the plate',
            'put the white mug on the plate and the chocolate pudding to the right of the plate',
            'move the white mug onto the plate and move the chocolate pudding to the right of the plate',
            'the white mug goes on the plate and the chocolate pudding goes to the right of the plate',
            'the white mug should be placed on the plate, and the chocolate pudding to the right of the plate',
            'please put the white mug on the plate and the chocolate pudding to the right of the plate',
            'could you put the white mug on the plate and the chocolate pudding to the right of the plate?',
            'I need the white mug on the plate and the chocolate pudding to the right of the plate',
            'your task is to put the white mug on the plate and the chocolate pudding to the right of the plate',
            'pick up the white mug and set it on the plate, and put the chocolate pudding to the right of the plate',
            'Put the white mug on the plate, and put the chocolate pudding to the right of the plate, please.',
            'go ahead and place the white mug on the plate and the chocolate pudding to the right of the plate',
            'put the white mug on the plate and put the chocolate pudding just to the right of the plate',
            'get the white mug onto the plate and the chocolate pudding to the right of the plate',
            'make sure the white mug ends up on the plate and the chocolate pudding ends up to the right of the plate',
            'the white mug belongs on the plate and the chocolate pudding belongs to the right of the plate',
            'we want the white mug on the plate and the chocolate pudding to the right of the plate',
            'set the white mug on top of the plate and the chocolate pudding to the right of the plate',
            'can you place the white mug on the plate and the chocolate pudding to the right of the plate?',
        ]),
    'put the yellow and white mug in the microwave and close it': dict(
        suite='libero_10',
        must=[['yellow and white mug'], ['microwave'], ['close', 'closed', 'shut']],
        never=['plate', 'chocolate pudding', 'drawer', 'basket', 'stove'],
        rewordings=[
            'place the yellow and white mug in the microwave and close it',
            'put the yellow and white mug into the microwave, then close the microwave',
            'set the yellow and white mug inside the microwave and shut it',
            'move the yellow and white mug into the microwave and close the door',
            'pick up the yellow and white mug, put it in the microwave, and close the microwave',
            'the yellow and white mug should go in the microwave, and the microwave should then be closed',
            'please put the yellow and white mug in the microwave and close it',
            'could you put the yellow and white mug in the microwave and close it?',
            'I need the yellow and white mug put in the microwave and the microwave closed',
            'your task is to put the yellow and white mug in the microwave and close it',
            'take the yellow and white mug, place it in the microwave, and shut the microwave door',
            'Put the yellow and white mug in the microwave, and then close it.',
            'go ahead and put the yellow and white mug in the microwave, then shut the microwave',
            'put the yellow and white mug inside the microwave and close the microwave afterwards',
            'get the yellow and white mug into the microwave and close it',
            'make sure the yellow and white mug ends up in the microwave with the door closed',
            'first put the yellow and white mug in the microwave, then close the microwave',
            'we want the yellow and white mug inside the microwave, so put it in and close the door',
            'put the yellow and white mug in the microwave and shut the door',
            'can you place the yellow and white mug in the microwave and close it?',
        ]),
    'turn on the stove and put the moka pot on it': dict(
        suite='libero_10',
        must=[TURN_ON, ['stove'], ['moka pot'],
              ['on it', 'on the stove', 'onto it', 'onto the stove', 'on top of it', 'on top of the stove']],
        never=['both', 'two', 'basket', 'mug', 'drawer', 'microwave', 'book', 'turn off'],
        rewordings=[
            'switch on the stove and put the moka pot on it',
            'turn the stove on and place the moka pot on it',
            'turn on the stove and place the moka pot on the stove',
            'switch the stove on and set the moka pot on it',
            'turn on the stove and set the moka pot on top of it',
            'the stove should be turned on and the moka pot placed on it',
            'please turn on the stove and put the moka pot on it',
            'could you turn on the stove and put the moka pot on it?',
            'I need the stove turned on and the moka pot put on it',
            'your task is to turn on the stove and put the moka pot on it',
            'turn on the stove, pick up the moka pot, and place it on the stove',
            'Turn on the stove, and place the moka pot on it.',
            'go ahead and turn on the stove and put the moka pot on it',
            'get the stove turned on and the moka pot onto it',
            'make sure the stove is turned on and the moka pot is on it',
            'turn on the stove and move the moka pot onto the stove',
            'switch on the stove and place the moka pot on top of the stove',
            'we want the stove turned on and the moka pot on it',
            'turn the stove on and put the moka pot onto it',
            'can you turn on the stove and put the moka pot on it?',
        ]),
}


def chosen(task, frames):
    """A fixed 20 of the frames for this task, in frame order."""
    seed = int(hashlib.sha256(f'reword-v1:{task}'.encode()).hexdigest()[:16], 16)
    return sorted(random.Random(seed).sample(range(len(frames)), R.PER_TASK))


def pick(options, k):
    return options[k % len(options)]


def build():
    tasks = {}
    for number, (task, spec) in enumerate(SPATIAL.items()):
        rewordings = [SPATIAL_FRAMES[k].format(L=pick(spec['L'], k + number), R=pick(spec['R'], k + number))
                      for k in chosen(task, SPATIAL_FRAMES)]
        tasks[task] = dict(suite='libero_spatial', must=spec['must'], never=spec['never'], rewordings=rewordings)
    for number, (name, (plain, container)) in enumerate(OBJECTS.items()):
        task = f'pick up the {name} and place it in the basket'
        others = [o for n, (names, _) in OBJECTS.items() if n != name for o in names]
        rewordings = [OBJECT_FRAMES[k].format(O=pick(plain, k + number), C=container) for k in chosen(task, OBJECT_FRAMES)]
        tasks[task] = dict(suite='libero_object', must=[plain, ['basket']], never=others + ['both'], rewordings=rewordings)
    for task, spec in PUT.items():
        rewordings = [PUT_FRAMES[k].format(A=spec['A'], B=spec['B'], B2=spec['B2'], B3=spec['B3']) for k in chosen(task, PUT_FRAMES)]
        tasks[task] = dict(suite='libero_goal', must=spec['must'], never=spec['never'], rewordings=rewordings)
    for task, spec in BOTH.items():
        assert len(BOTH_FRAMES) == R.PER_TASK
        tasks[task] = dict(suite='libero_10', must=spec['must'], never=spec['never'],
                           rewordings=[frame.format(X=spec['X'], Y=spec['Y']) for frame in BOTH_FRAMES])
    for task, spec in SINGLE.items():
        entry = dict(suite=spec['suite'], must=spec['must'], never=spec['never'], rewordings=spec['rewordings'])
        if 'pattern' in spec:
            entry['pattern'] = spec['pattern']
        tasks[task] = entry
    return dict(
        version=1, per_task=R.PER_TASK,
        written_from='the 40 training instructions of lerobot/libero_plus only',
        benchmark_instructions_used=False,
        use='Run P: each training instruction is replaced by one of its rewordings with a fixed probability',
        tasks=dict(sorted(tasks.items(), key=lambda item: (item[1]['suite'], item[0]))))


if __name__ == '__main__':
    out = Path(sys.argv[1])
    assert not out.exists(), f'{out} exists'
    table = build()
    problems = R.validate(table)
    if problems:
        print('\n'.join(problems))
        sys.exit(1)
    blob = (json.dumps(table, indent=1) + '\n').encode()
    out.write_bytes(blob)
    print(f'{out}: {len(table["tasks"])} tasks, {sum(len(e["rewordings"]) for e in table["tasks"].values())} rewordings, '
          f'sha256 {hashlib.sha256(blob).hexdigest()}')
